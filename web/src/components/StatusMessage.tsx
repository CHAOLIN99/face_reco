export type AppStatus =
  | { kind: 'idle' }
  | { kind: 'model-loading' }
  | { kind: 'embedder-loading' }
  | { kind: 'ready'; hint?: string }
  | { kind: 'processing' }
  | { kind: 'enrolling' }
  | { kind: 'result'; count: number; hint?: string }
  | { kind: 'error'; message: string };

interface StatusMessageProps {
  status: AppStatus;
}

export function StatusMessage({ status }: StatusMessageProps) {
  switch (status.kind) {
    case 'idle':
      return null;
    case 'model-loading':
      return (
        <p className="status status--loading" role="status" aria-live="polite">
          Loading face detector…
        </p>
      );
    case 'embedder-loading':
      return (
        <p className="status status--loading" role="status" aria-live="polite">
          Loading recognition model (≈44 MB)…
        </p>
      );
    case 'ready':
      return (
        <div className="status status--ready" role="status" aria-live="polite">
          <p className="status-line">Ready — choose an image to detect faces.</p>
          {status.hint ? <p className="status-hint">{status.hint}</p> : null}
        </div>
      );
    case 'processing':
      return (
        <p className="status status--processing" role="status" aria-live="polite">
          Detecting faces…
        </p>
      );
    case 'enrolling':
      return (
        <p className="status status--processing" role="status" aria-live="polite">
          Enrolling face…
        </p>
      );
    case 'result': {
      let text: string;
      if (status.count === 0) {
        text = 'No faces detected';
      } else if (status.count === 1) {
        text = '1 face detected';
      } else {
        text = `${status.count} faces detected`;
      }
      return (
        <div className="status status--result" role="status" aria-live="polite">
          <p className="status-line">{text}</p>
          {status.hint ? <p className="status-hint">{status.hint}</p> : null}
        </div>
      );
    }
    case 'error':
      return (
        <p className="status status--error" role="alert">
          {status.message}
        </p>
      );
    default: {
      const _exhaustive: never = status;
      return _exhaustive;
    }
  }
}
