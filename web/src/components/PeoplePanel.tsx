import { useId, useRef, useState, type FormEvent } from 'react';

import type { GalleryPerson } from '../recognition/gallery';
import { PERSON_NAME_MAX } from '../recognition/constants';

interface PeoplePanelProps {
  people: readonly GalleryPerson[];
  staleCount: number;
  galleryError: string | null;
  actionStatus?: string | null;
  busy: boolean;
  onEnroll: (name: string, file: File) => void;
  onDeletePerson: (id: string, displayName: string) => void;
  onForgetEveryone: () => void;
}

export function PeoplePanel({
  people,
  staleCount,
  galleryError,
  actionStatus = null,
  busy,
  onEnroll,
  onDeletePerson,
  onForgetEveryone,
}: PeoplePanelProps) {
  const nameId = useId();
  const fileId = useId();
  const fileRef = useRef<HTMLInputElement>(null);
  const [name, setName] = useState('');
  const [formError, setFormError] = useState<string | null>(null);

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    setFormError(null);
    if (name.trim().length === 0) {
      setFormError('Enter a name.');
      return;
    }
    const file = fileRef.current?.files?.item(0) ?? null;
    if (!file) {
      setFormError('Choose a photo to enroll.');
      return;
    }
    onEnroll(name, file);
    if (fileRef.current) {
      fileRef.current.value = '';
    }
  }

  return (
    <section
      className="people-panel"
      role="tabpanel"
      id="panel-people"
      aria-labelledby="tab-people"
    >
      <p className="privacy-note people-privacy">
        Face data is stored only in this browser as numbers (no photos) until
        you delete it.
      </p>

      {galleryError ? (
        <p className="status status--error" role="alert">
          {galleryError}
        </p>
      ) : null}

      {formError ? (
        <p className="status status--error" role="alert">
          {formError}
        </p>
      ) : null}

      {actionStatus ? (
        <p className="status status--result" role="status">
          {actionStatus}
        </p>
      ) : null}

      {staleCount > 0 ? (
        <p className="status status--warning" role="status">
          {staleCount === 1
            ? '1 enrolled person was saved with a different recognition model and must be re-enrolled before matching.'
            : `${staleCount} enrolled people were saved with a different recognition model and must be re-enrolled before matching.`}
        </p>
      ) : null}

      <form className="people-form" onSubmit={handleSubmit}>
        <div className="people-form-row">
          <label htmlFor={nameId}>Name</label>
          <input
            id={nameId}
            type="text"
            value={name}
            maxLength={PERSON_NAME_MAX}
            disabled={busy}
            onChange={(e) => setName(e.target.value)}
            autoComplete="off"
          />
        </div>
        <div className="people-form-row">
          <label htmlFor={fileId}>Photo (exactly one face)</label>
          <input
            ref={fileRef}
            id={fileId}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            disabled={busy}
          />
        </div>
        <button type="submit" className="dropzone-button" disabled={busy}>
          Add photo
        </button>
      </form>

      {people.length === 0 ? (
        <p className="people-empty" role="status">
          No people enrolled yet.
        </p>
      ) : (
        <ul className="people-list">
          {people.map((person) => (
            <li key={person.id} className="people-list-item">
              <div>
                <span className="people-name">{person.displayName}</span>
                <span className="people-meta">
                  {' '}
                  · {person.embeddings.length} photo
                  {person.embeddings.length === 1 ? '' : 's'}
                </span>
              </div>
              <button
                type="button"
                className="people-delete"
                disabled={busy}
                onClick={() => onDeletePerson(person.id, person.displayName)}
              >
                Delete
              </button>
            </li>
          ))}
        </ul>
      )}

      {people.length > 0 ? (
        <button
          type="button"
          className="people-forget"
          disabled={busy}
          onClick={onForgetEveryone}
        >
          Forget everyone
        </button>
      ) : null}
    </section>
  );
}
