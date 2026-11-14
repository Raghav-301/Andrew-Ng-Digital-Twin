export interface GroundedChunk {
  id: string | number;
  score: number;
  content: string;
  chunk_snippet?: string;
  heading?: string;
  doc_name: string;
  title: string;
  source_url: string;
  pdf_url?: string;
  doc_type: 'paper' | 'letter';
  page_number?: number | string;
  chunk_index?: number;
  table_json?: any;
  is_section_expanded?: boolean;
}

export interface SearchRequest {
  query: string;
  vectors?: number[][];
  keywords?: string[];
  expanded_queries?: string[];
  metadata_filter?: {
    doc_type?: 'paper' | 'letter' | 'research_paper' | 'editorial_letter';
    year_range?: [number, number];
    doc_name?: string;
  };
  limit?: number;
}

export interface RewriteResponse {
  canonical_query: string;
  expanded_queries: string[];
  keywords: string[];
  metadata_filter: {
    doc_type?: 'paper' | 'letter' | 'research_paper' | 'editorial_letter';
    year_range?: [number, number];
    doc_name?: string;
  };
  is_on_topic: boolean;
  intent: string;
}

export interface SearchResponse {
  chunks: GroundedChunk[];
  max_score: number;
  insufficient_grounding: boolean;
  total_candidates: number;
  rewritten_queries?: string[];
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  citations?: GroundedChunk[];
  rewritten_queries?: string[];
  isVoiceMode?: boolean;
  timestamp: number;
}

