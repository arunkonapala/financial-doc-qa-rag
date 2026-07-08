import { Component, OnInit, signal } from '@angular/core';
import { DatePipe } from '@angular/common';
import { FormsModule } from '@angular/forms';
import {
  AskResponse,
  IndexedDocument,
  QaService,
} from './qa.service';

interface QaTurn {
  question: string;
  response?: AskResponse;
  error?: string;
  pending: boolean;
}

@Component({
  selector: 'app-root',
  imports: [FormsModule, DatePipe],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit {
  protected readonly documents = signal<IndexedDocument[]>([]);
  protected readonly uploading = signal(false);
  protected readonly uploadError = signal<string | null>(null);
  protected readonly turns = signal<QaTurn[]>([]);
  protected readonly asking = signal(false);

  protected question = '';

  constructor(private readonly qa: QaService) {}

  ngOnInit(): void {
    this.refreshDocuments();
  }

  private refreshDocuments(): void {
    this.qa.listDocuments().subscribe({
      next: (docs) => this.documents.set(docs),
      error: () => this.uploadError.set('Backend unreachable — is uvicorn running on port 8000?'),
    });
  }

  protected onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = ''; // allow re-selecting the same file
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      this.uploadError.set('Only PDF files are supported.');
      return;
    }

    this.uploading.set(true);
    this.uploadError.set(null);
    this.qa.uploadDocument(file).subscribe({
      next: () => {
        this.uploading.set(false);
        this.refreshDocuments();
      },
      error: (err) => {
        this.uploading.set(false);
        this.uploadError.set(err?.error?.detail ?? 'Upload failed — check the backend logs.');
      },
    });
  }

  protected ask(): void {
    const q = this.question.trim();
    if (q.length < 3 || this.asking()) return;

    const turn: QaTurn = { question: q, pending: true };
    this.turns.update((t) => [turn, ...t]);
    this.asking.set(true);
    this.question = '';

    this.qa.ask(q).subscribe({
      next: (res) => {
        this.patchTurn(turn, { response: res, pending: false });
        this.asking.set(false);
      },
      error: (err) => {
        this.patchTurn(turn, {
          error: err?.error?.detail ?? 'Request failed — is the backend running?',
          pending: false,
        });
        this.asking.set(false);
      },
    });
  }

  private patchTurn(turn: QaTurn, patch: Partial<QaTurn>): void {
    this.turns.update((all) => all.map((t) => (t === turn ? { ...t, ...patch } : t)));
  }
}
