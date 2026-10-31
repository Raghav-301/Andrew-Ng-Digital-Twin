import { NextRequest, NextResponse } from "next/server";
import { QdrantClient } from "@qdrant/js-client-rest";
import manifestData from "@/lib/metadata_manifest.json";
import { GroundedChunk, SearchResponse } from "@/lib/types";

const manifest: Record<string, { title: string; url: string; year?: number | null; doc_type?: string }> = manifestData;

// Initialize Qdrant Client securely with server-only environment variables
const qdrant = new QdrantClient({
  url: process.env.QDRANT_URL,
  apiKey: process.env.QDRANT_API_KEY,
  checkCompatibility: false,
});

const COLLECTION_NAME = "research_papers_multimodal";
const CONFIDENCE_CUTOFF = 0.50; // User-configured confidence threshold

function resolveDocMetadata(docName: string, fallbackType: string) {
  // Normalize filename to alphanumeric key
  const baseName = docName.replace(/\.pdf$/i, "").replace(/[^a-zA-Z0-9]/g, "").toLowerCase();
  
  if (manifest[baseName]) {
    const isLetter = manifest[baseName].doc_type === 'editorial_letter' || manifest[baseName].doc_type === 'letter';
    return {
      title: manifest[baseName].title,
      url: manifest[baseName].url,
      type: isLetter ? 'letter' : 'paper',
      year: manifest[baseName].year
    };
  }

  // Format clean title from CamelCase/PascalCase filename
  const cleanTitle = docName
    .replace(/\.pdf$/i, "")
    .replace(/([A-Z])/g, " $1")
    .replace(/_/g, " ")
    .trim();

  const isLetter = docName.toLowerCase().includes("batch") || fallbackType === "editorial_letter" || fallbackType === "letter";
  const url = isLetter 
    ? "https://www.deeplearning.ai/the-batch/"
    : "https://scholar.google.com/citations?user=mG4imMEAAAAJ";

  return {
    title: cleanTitle,
    url: url,
    type: isLetter ? 'letter' : 'paper',
    year: undefined
  };
}

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const { vectors, keywords, metadata_filter, limit = 10 } = body;

    const hasVectors = Array.isArray(vectors) && vectors.length > 0 && Array.isArray(vectors[0]);
    const searchFilter: any = {};
    const mustConditions: any[] = [];

    if (metadata_filter?.doc_type) {
      const dt = metadata_filter.doc_type;
      const qdrantType = (dt === 'paper' || dt === 'research_paper') ? 'research_paper' : 'editorial_letter';
      mustConditions.push({
        key: "doc_type",
        match: { value: qdrantType }
      });
    }

    if (Array.isArray(metadata_filter?.year_range) && metadata_filter.year_range.length === 2) {
      mustConditions.push({
        key: "year",
        range: {
          gte: metadata_filter.year_range[0],
          lte: metadata_filter.year_range[1]
        }
      });
    }

    if (metadata_filter?.doc_name) {
      mustConditions.push({
        key: "doc_name",
        match: { value: metadata_filter.doc_name }
      });
    }

    if (mustConditions.length > 0) {
      searchFilter.must = mustConditions;
    }

    // Candidate collectors
    const denseCandidatesMap = new Map<string | number, { score: number; payload: any; rank: number }>();
    const keywordCandidatesMap = new Map<string | number, { score: number; payload: any; rank: number }>();

    // Route A: Multi-Query Dense Semantic Retrieval
    if (hasVectors) {
      const vectorList = vectors as number[][];
      const queryResults = await Promise.all(
        vectorList.map(async (vec) => {
          const res = await qdrant.query(COLLECTION_NAME, {
            query: vec,
            filter: Object.keys(searchFilter).length > 0 ? searchFilter : undefined,
            limit: 30,
            with_payload: true,
          });
          return res.points || [];
        })
      );

      // Recurrence frequency voting across multi-query vectors
      const recurrenceCounts = new Map<string | number, { count: number; totalScore: number; point: any }>();

      for (const resList of queryResults) {
        for (const pt of resList) {
          const existing = recurrenceCounts.get(pt.id);
          if (existing) {
            existing.count += 1;
            existing.totalScore += pt.score;
          } else {
            recurrenceCounts.set(pt.id, { count: 1, totalScore: pt.score, point: pt });
          }
        }
      }

      // Sort by recurrence count (descending), tie-breaker by average score
      const sortedByRecurrence = Array.from(recurrenceCounts.values()).sort((a, b) => {
        if (b.count !== a.count) return b.count - a.count;
        return (b.totalScore / b.count) - (a.totalScore / a.count);
      });

      // Top 30 dense candidates
      sortedByRecurrence.slice(0, 30).forEach((item, index) => {
        denseCandidatesMap.set(item.point.id, {
          score: item.totalScore / item.count,
          payload: item.point.payload,
          rank: index + 1
        });
      });
    }

    // Route B: BM25 Lexical Keyword Retrieval
    if (Array.isArray(keywords) && keywords.length > 0) {
      const keywordQuery = keywords.join(" ");
      try {
        const shouldKeywords = keywords.map((kw: string) => ({
          key: "content",
          match: { text: kw }
        }));
        const kwResults = await qdrant.scroll(COLLECTION_NAME, {
          filter: {
            must: mustConditions.length > 0 ? mustConditions : undefined,
            should: shouldKeywords
          },
          limit: 30,
          with_payload: true,
        });

        if (kwResults?.points) {
          kwResults.points.forEach((pt: any, index: number) => {
            keywordCandidatesMap.set(pt.id, {
              score: 1.0,
              payload: pt.payload,
              rank: index + 1
            });
          });
        }
      } catch (err) {
        console.warn("Keyword search scroll fallback:", err);
      }
    }

    // Weighted Reciprocal Rank Fusion (Weighted RRF: 0.7 Semantic / 0.3 Keyword, k=60)
    const k = 60;
    const allCandidateIds = new Set([
      ...Array.from(denseCandidatesMap.keys()),
      ...Array.from(keywordCandidatesMap.keys())
    ]);

    const scoredCandidates: Array<{ id: string | number; rrfScore: number; cosineScore: number; payload: any }> = [];

    for (const id of Array.from(allCandidateIds)) {
      const dense = denseCandidatesMap.get(id);
      const kw = keywordCandidatesMap.get(id);

      const rDense = dense ? 0.7 / (k + dense.rank) : 0;
      const rKw = kw ? 0.3 / (k + kw.rank) : 0;
      const rrfScore = rDense + rKw;

      const payload = dense?.payload || kw?.payload;
      const cosineScore = dense ? dense.score : 0;

      scoredCandidates.push({
        id,
        rrfScore,
        cosineScore,
        payload
      });
    }

    // Sort by final Weighted RRF score
    scoredCandidates.sort((a, b) => b.rrfScore - a.rrfScore);

    const maxCosine = scoredCandidates.length > 0 
      ? Math.max(...scoredCandidates.map(c => c.cosineScore)) 
      : 0;

    // Layer 2 Guardrail: Confidence cutoff check
    const insufficientGrounding = scoredCandidates.length === 0 || maxCosine < CONFIDENCE_CUTOFF;

    // Format top-K grounded chunks with manifest titles and URLs, and expand to full section
    const topCandidates = scoredCandidates.slice(0, limit);

    // Fetch surrounding section chunks for each unique document in parallel
    const docNames = Array.from(new Set(topCandidates.map(c => c.payload?.doc_name).filter(Boolean)));
    const docChunksCache = new Map<string, any[]>();

    await Promise.all(
      docNames.map(async (docName) => {
        try {
          const res = await qdrant.scroll(COLLECTION_NAME, {
            filter: {
              must: [{ key: "doc_name", match: { value: docName } }]
            },
            limit: 100,
            with_payload: true
          });
          if (res?.points) {
            const sorted = [...res.points].sort((a: any, b: any) => {
              const pA = a.payload?.page_number ?? 0;
              const pB = b.payload?.page_number ?? 0;
              if (pA !== pB) return pA - pB;
              const cA = a.payload?.chunk_index ?? 0;
              const cB = b.payload?.chunk_index ?? 0;
              return cA - cB;
            });
            docChunksCache.set(docName, sorted);
          }
        } catch (e) {
          console.warn(`Failed to scroll section chunks for ${docName}:`, e);
        }
      })
    );

    const chunks: GroundedChunk[] = topCandidates.map(c => {
      const docName = c.payload?.doc_name || "Unknown Document";
      const docTypeRaw = c.payload?.doc_type || "research_paper";
      const meta = resolveDocMetadata(docName, docTypeRaw);
      const originalContent = c.payload?.content || "";
      const currentHeading = c.payload?.heading;
      const currentPage = c.payload?.page_number;

      // Section Expansion
      let expandedContent = originalContent;
      let isSectionExpanded = false;
      let displayPage: number | string | undefined = currentPage;

      const allDocPoints = docChunksCache.get(docName) || [];
      if (allDocPoints.length > 0) {
        const matchIdx = allDocPoints.findIndex((pt: any) => pt.id === c.id);
        if (matchIdx !== -1) {
          // Robust Section Detection: check for section numbering like "7.3" or exact heading
          const sectionNumMatch = currentHeading ? currentHeading.match(/^(\d+(\.\d+)*)/) : null;
          const sectionPrefix = sectionNumMatch ? sectionNumMatch[1] : null;

          const isSameSection = (h: string | undefined, pNum: number | undefined) => {
            if (!h && !currentHeading) {
              return typeof pNum === 'number' && typeof currentPage === 'number' && Math.abs(pNum - currentPage) <= 1;
            }
            if (sectionPrefix && h) {
              return h.startsWith(sectionPrefix) || (currentHeading && h.toLowerCase().includes(currentHeading.toLowerCase().split(' ')[1] || ''));
            }
            if (currentHeading && h) {
              return h === currentHeading || h.toLowerCase() === currentHeading.toLowerCase();
            }
            return false;
          };

          // Collect all points belonging to this section
          const sectionPoints = allDocPoints.filter((pt: any) => 
            isSameSection(pt.payload?.heading, pt.payload?.page_number)
          );

          let windowPoints: any[] = [];
          if (sectionPoints.length > 0) {
            windowPoints = sectionPoints;
          } else {
            // Fallback for slide decks: group adjacent slides within ±2 pages
            const pStart = Math.max(0, matchIdx - 1);
            const pEnd = Math.min(allDocPoints.length - 1, matchIdx + 1);
            windowPoints = allDocPoints.slice(pStart, pEnd + 1);
          }

          if (windowPoints.length > 1) {
            // Deduplicate and assemble full section text in order
            expandedContent = windowPoints
              .map((pt: any) => pt.payload?.content || "")
              .filter(Boolean)
              .join("\n\n");
            isSectionExpanded = true;

            const pages = windowPoints.map((pt: any) => pt.payload?.page_number).filter(Boolean);
            if (pages.length > 0) {
              const minP = Math.min(...pages);
              const maxP = Math.max(...pages);
              displayPage = minP === maxP ? minP : `${minP}–${maxP}`;
            }
          }
        }
      }

      return {
        id: c.id,
        score: c.rrfScore,
        content: expandedContent,
        chunk_snippet: originalContent,
        heading: currentHeading,
        doc_name: docName,
        title: meta.title,
        source_url: meta.url,
        doc_type: (meta.type === 'letter' ? 'letter' : 'paper'),
        page_number: displayPage,
        chunk_index: c.payload?.chunk_index,
        table_json: c.payload?.table_json,
        is_section_expanded: isSectionExpanded
      };
    });

    const response: SearchResponse = {
      chunks,
      max_score: maxCosine,
      insufficient_grounding: insufficientGrounding,
      total_candidates: scoredCandidates.length
    };

    return NextResponse.json(response);
  } catch (error: any) {
    console.error("Search Proxy Error:", error);
    return NextResponse.json(
      { error: "Internal Search Error", details: error.message },
      { status: 500 }
    );
  }
}
