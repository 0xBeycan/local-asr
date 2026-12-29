import { FileAudio, FileVideo, Sparkles, UploadCloud, X } from "lucide-react";
import { type DragEvent, useRef, useState } from "react";

import type { Language, Model } from "../api";
import { bytes } from "../format";
import { Button, Card, Label, cx, field } from "./ui";

export interface UploadOptions {
  model: string;
  language: string;
  prompt: string;
  align: boolean;
}

interface Props {
  models: Model[];
  languages: Language[];
  options: UploadOptions;
  onOptions: (options: UploadOptions) => void;
  onSubmit: (files: File[]) => Promise<void>;
  openRouterReady: boolean;
}

export function Upload({ models, languages, options, onOptions, onSubmit, openRouterReady }: Props) {
  const [files, setFiles] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const local = models.filter((m) => m.engine === "local");
  const remote = models.filter((m) => m.engine === "openrouter");
  const selected = models.find((m) => m.id === options.model);
  const needsKey = selected?.engine === "openrouter" && !openRouterReady;
  const lang = languages.find((l) => l.code === options.language);
  const alignNote =
    options.language && lang && !lang.align ? "No word times for this language" : "Precise subtitles and seeking";

  function add(list: FileList | null) {
    if (!list) return;
    const picked = Array.from(list).filter((f) => f.type.startsWith("audio/") || f.type.startsWith("video/") || !f.type);
    setFiles((prev) => [...prev, ...picked]);
  }

  function drop(e: DragEvent) {
    e.preventDefault();
    setDragging(false);
    add(e.dataTransfer.files);
  }

  async function submit() {
    setBusy(true);
    try {
      await onSubmit(files);
      setFiles([]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card className="p-4">
      <h2 className="mb-3 text-sm font-semibold">New transcription</h2>

      <div
        role="button"
        tabIndex={0}
        onClick={() => input.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={drop}
        className={cx(
          "group flex cursor-pointer flex-col items-center justify-center gap-2 rounded-2xl border-2 border-dashed px-4 py-7 text-center transition",
          dragging
            ? "border-accent-500 bg-accent-500/10"
            : "border-zinc-300 hover:border-accent-500/60 hover:bg-accent-500/5 dark:border-zinc-700",
        )}
      >
        <div className="rounded-full bg-accent-500/10 p-3 text-accent-600 transition group-hover:scale-105 dark:text-accent-400">
          <UploadCloud className="size-6" />
        </div>
        <div className="text-sm font-medium">Drop audio or video</div>
        <div className="text-xs text-zinc-500">or click to choose · mp3, wav, m4a, mp4, mov, webm…</div>
        <input
          ref={input}
          type="file"
          multiple
          accept="audio/*,video/*"
          className="hidden"
          onChange={(e) => {
            add(e.target.files);
            e.target.value = "";
          }}
        />
      </div>

      {files.length > 0 && (
        <ul className="scroll-thin mt-3 max-h-40 space-y-1.5 overflow-y-auto">
          {files.map((f, i) => (
            <li
              key={`${f.name}-${i}`}
              className="flex items-center gap-2 rounded-lg bg-zinc-100 px-2.5 py-1.5 text-xs dark:bg-zinc-800/70"
            >
              {f.type.startsWith("video/") ? (
                <FileVideo className="size-4 shrink-0 text-zinc-500" />
              ) : (
                <FileAudio className="size-4 shrink-0 text-zinc-500" />
              )}
              <span className="min-w-0 flex-1 truncate">{f.name}</span>
              <span className="text-zinc-500">{bytes(f.size)}</span>
              <button
                type="button"
                aria-label={`Remove ${f.name}`}
                className="rounded p-0.5 text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100"
                onClick={() => setFiles(files.filter((_, j) => j !== i))}
              >
                <X className="size-3.5" />
              </button>
            </li>
          ))}
        </ul>
      )}

      <div className="mt-4 space-y-3">
        <div>
          <Label hint={selected?.engine === "openrouter" ? "OpenRouter · billed by OpenRouter" : "runs here · free"}>
            Model
          </Label>
          <select
            className={field}
            value={options.model}
            onChange={(e) => onOptions({ ...options, model: e.target.value })}
          >
            <optgroup label="Local">
              {local.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </optgroup>
            {remote.length > 0 && (
              <optgroup label="OpenRouter">
                {remote.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </optgroup>
            )}
          </select>
          {needsKey && (
            <p className="mt-1.5 text-xs text-amber-600 dark:text-amber-400">
              Add an OpenRouter API key in Settings to use this model.
            </p>
          )}
        </div>

        <div>
          <Label>Language</Label>
          <select
            className={field}
            value={options.language}
            onChange={(e) => onOptions({ ...options, language: e.target.value })}
          >
            <option value="">Detect automatically</option>
            {languages.map((l) => (
              <option key={l.code} value={l.code}>
                {l.name}
              </option>
            ))}
          </select>
        </div>

        <div>
          <Label hint="optional">Context or names</Label>
          <textarea
            className={cx(field, "min-h-16 resize-y")}
            placeholder="Words the model should get right: names, brands, terms…"
            value={options.prompt}
            onChange={(e) => onOptions({ ...options, prompt: e.target.value })}
          />
        </div>

        <label className="flex cursor-pointer items-center justify-between gap-3 rounded-xl border border-zinc-200 px-3 py-2.5 dark:border-zinc-800">
          <span>
            <span className="block text-sm font-medium">Word timestamps</span>
            <span className="block text-xs text-zinc-500">{alignNote}</span>
          </span>
          <input
            type="checkbox"
            className="peer sr-only"
            checked={options.align}
            onChange={(e) => onOptions({ ...options, align: e.target.checked })}
          />
          <span className="relative h-6 w-11 shrink-0 rounded-full bg-zinc-300 transition peer-checked:bg-accent-600 peer-focus-visible:ring-2 peer-focus-visible:ring-accent-500/50 after:absolute after:top-0.5 after:left-0.5 after:size-5 after:rounded-full after:bg-white after:shadow after:transition peer-checked:after:translate-x-5 dark:bg-zinc-700" />
        </label>

        <Button
          variant="primary"
          className="w-full py-2.5"
          disabled={files.length === 0 || busy || needsKey || !options.model}
          onClick={submit}
        >
          <Sparkles className="size-4" />
          {busy ? "Uploading…" : files.length > 1 ? `Transcribe ${files.length} files` : "Transcribe"}
        </Button>
      </div>
    </Card>
  );
}
