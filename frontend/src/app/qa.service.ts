import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

// ---- Types mirroring the backend's Pydantic schemas ----

export interface IndexedDocument {
  filename: string;
  pages: number;
  chunks: number;
  storage_uri: string;
  uploaded_at: string;
}

export interface SourceCitation {
  document: string;
  page: number;
  quote: string;
}

export interface RetrievedChunk {
  document: string;
  page: number;
  preview: string;
}

export interface AskResponse {
  question: string;
  answer: string;
  answerable: boolean;
  sources: SourceCitation[];
  retrieved_chunks: RetrievedChunk[];
}

export interface HealthResponse {
  status: string;
  model: string;
  embeddings: string;
  storage: string;
  documents_indexed: number;
}

@Injectable({ providedIn: 'root' })
export class QaService {
  private readonly http = inject(HttpClient);

  health(): Observable<HealthResponse> {
    return this.http.get<HealthResponse>('/api/health');
  }

  listDocuments(): Observable<IndexedDocument[]> {
    return this.http.get<IndexedDocument[]>('/api/documents');
  }

  uploadDocument(file: File): Observable<IndexedDocument> {
    const form = new FormData();
    form.append('file', file);
    return this.http.post<IndexedDocument>('/api/documents', form);
  }

  ask(question: string): Observable<AskResponse> {
    return this.http.post<AskResponse>('/api/ask', { question });
  }
}
