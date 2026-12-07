import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { StatusMessage } from './StatusMessage';

describe('StatusMessage', () => {
  it('renders the no-faces result state', () => {
    render(<StatusMessage status={{ kind: 'result', count: 0 }} />);
    expect(screen.getByRole('status')).toHaveTextContent(/no faces detected/i);
  });

  it('renders recognition model loading', () => {
    render(<StatusMessage status={{ kind: 'embedder-loading' }} />);
    expect(screen.getByRole('status')).toHaveTextContent(
      /loading recognition model/i,
    );
  });

  it('renders the error state', () => {
    render(
      <StatusMessage
        status={{ kind: 'error', message: 'Something went wrong loading the image.' }}
      />,
    );
    expect(screen.getByRole('alert')).toHaveTextContent(
      'Something went wrong loading the image.',
    );
  });
});