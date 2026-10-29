export interface GroundedChunk {
  id: string | number;
  score: number;
  content: string;
  heading?: string;
  doc_name: string;
  title: string;
  source_url: string;
  doc_type: 'paper' | 'letter';
  page_number?: number;
  chunk_index?: number;
  table_json?: any;
}

export interface SearchRequest {
  query: string;
  vectors?: number[][];
  keywords?: string[];
  metadata_filter?: {
    doc_type?: 'paper' | 'letter';
    year_range?: [number, number];
    doc_name?: string;
  };
  limit?: number;
}

export interface SearchResponse {
  chunks: GroundedChunk[];
  max_score: number;
  insufficient_grounding: boolean;
  total_candidates: number;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  citations?: GroundedChunk[];
  isVoiceMode?: boolean;
  timestamp: number;
}

