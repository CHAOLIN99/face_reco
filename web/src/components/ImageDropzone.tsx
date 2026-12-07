import { useId, useRef, useState, type DragEvent, type ChangeEvent } from 'react';

import { ACCEPTED_MIME_TYPES, MAX_FILE_BYTES } from '../detection/constants';

interface ImageDropzoneProps {
  disabled?: boolean;
  onFile: (file: File) => void;
}

const ACCEPT = ACCEPTED_MIME_TYPES.join(',');

export function ImageDropzone({ disabled = false, onFile }: ImageDropzoneProps) {
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  function handleFiles(files: FileList | null) {
    const first = files?.item(0);
    if (first) {
      onFile(first);
    }
  }

  function onChange(event: ChangeEvent<HTMLInputElement>) {
    handleFiles(event.target.files);
    // Allow selecting the same file again.
    event.target.value = '';
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragOver(false);
    if (disabled) return;
    handleFiles(event.dataTransfer.files);
  }

  function onDragOver(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    if (!disabled) {
      setDragOver(true);
    }
  }

  function onDragLeave(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragOver(false);
  }

  return (
    <div
      className={`dropzone${dragOver ? ' dropzone--active' : ''}${disabled ? ' dropzone--disabled' : ''}`}
      onDrop={onDrop}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      role="group"
      aria-labelledby={`${inputId}-label`}
    >
      <label id={`${inputId}-label`} htmlFor={inputId} className="dropzone-label">
        Choose an image or drop one here
      </label>
      <p className="dropzone-hint">
        JPEG, PNG, or WebP — up to {MAX_FILE_BYTES / (1024 * 1024)} MB
      </p>
      <input
        ref={inputRef}
        id={inputId}
        type="file"
        accept={ACCEPT}
        disabled={disabled}
        onChange={onChange}
        className="dropzone-input"
      />
      <button
        type="button"
        className="dropzone-button"
        disabled={disabled}
        onClick={() => inputRef.current?.click()}
      >
        Browse files
      </button>
    </div>
  );
}