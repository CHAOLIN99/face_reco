export type AppStatus =
  | { kind: 'model-loading' }
  | { kind: 'ready' }
  | { kind: 'processing' }
  | { kind: 'result'; count: number }
  | { kind: 'error'; message: string };

interface StatusMessageProps {
  status: AppStatus;
}

export function StatusMessage({ status }: StatusMessageProps) {
  switch (status.kind) {
    case 'model-loading':
      return (
        <p className="status status--loading" role="status" aria-live="polite">
          Loading face detector…
        </p>
      );
    case 'ready':
      return (
        <p className="status status--ready" role="status" aria-live="polite">
          Ready — choose an image to detect faces.
        </p>
      );
    case 'processing':
      return (
        <p className="status status--processing" role="status" aria-live="polite">
          Detecting faces…
        </p>
      );
    case 'result':
      if (status.count === 0) {
        return (
          <p className="status status--empty" role="status" aria-live="polite">
            No faces detected
          </p>
        );
      }
      if (status.count === 1) {
        return (
          <p className="status status--result" role="status" aria-live="polite">
            1 face detected
          </p>
        );
      }
      return (
        <p className="status status--result" role="status" aria-live="polite">
          {status.count} faces detected
        </p>
      );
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