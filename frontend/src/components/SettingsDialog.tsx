import { KeyRound, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { type Health, api, token } from "../api";
import { Button, Label, field } from "./ui";

interface Props {
  open: boolean;
  health: Health | null;
  onClose: () => void;
  onSaved: () => void;
}

export function SettingsDialog({ open, health, onClose, onSaved }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [key, setKey] = useState("");
  const [access, setAccess] = useState(token.get());
  const [error, setError] = useState<string | null>(null);
  const source = health?.openrouter.key ?? null;

  useEffect(() => {
    if (open) dialog.current?.showModal();
    else dialog.current?.close();
  }, [open]);

  async function save(value: string | null) {
    setError(null);
    try {
      await api.saveOpenRouterKey(value);
      setKey("");
      onSaved();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <dialog
      ref={dialog}
      onClose={onClose}
      className="m-auto w-[min(32rem,calc(100vw-2rem))] rounded-2xl border border-zinc-200 bg-white p-0 text-zinc-900 shadow-2xl backdrop:bg-black/50 backdrop:backdrop-blur-sm dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-100"
    >
      <div className="flex items-center justify-between border-b border-zinc-200 px-5 py-3.5 dark:border-zinc-800">
        <h2 className="font-semibold">Settings</h2>
        <Button variant="ghost" className="p-1.5" aria-label="Close" onClick={onClose}>
          <X className="size-4" />
        </Button>
      </div>

      <div className="space-y-6 p-5">
        <section>
          <Label hint={<a className="underline" href="https://openrouter.ai/settings/keys" target="_blank" rel="noreferrer">get a key</a>}>
            OpenRouter API key
          </Label>
          <p className="mb-2 text-xs text-zinc-500">
            Lets you pick any of OpenRouter's speech-to-text models. Audio sent to those models leaves this computer;
            local models never do. The key is kept on this server only.
          </p>
          {source === "env" ? (
            <p className="rounded-xl bg-zinc-100 px-3 py-2 text-sm dark:bg-zinc-800">
              Set by the server's OPENROUTER_API_KEY.
            </p>
          ) : (
            <div className="flex gap-2">
              <input
                type="password"
                className={field}
                placeholder={source === "settings" ? "•••••••• saved — paste to replace" : "sk-or-…"}
                value={key}
                onChange={(e) => setKey(e.target.value)}
                autoComplete="off"
              />
              <Button variant="primary" disabled={!key.trim()} onClick={() => save(key.trim())}>
                <KeyRound className="size-4" />
                Save
              </Button>
              {source === "settings" && (
                <Button variant="danger" onClick={() => save(null)}>
                  Remove
                </Button>
              )}
            </div>
          )}
          {error && <p className="mt-2 text-xs text-red-500">{error}</p>}
        </section>

        <section>
          <Label hint={health?.auth ? "required by this server" : "not required"}>Access token</Label>
          <p className="mb-2 text-xs text-zinc-500">
            The server's LOCAL_ASR_API_KEY, when it has one. Stored in this browser only.
          </p>
          <div className="flex gap-2">
            <input
              type="password"
              className={field}
              value={access}
              onChange={(e) => setAccess(e.target.value)}
              autoComplete="off"
            />
            <Button
              onClick={() => {
                token.set(access.trim());
                onSaved();
              }}
            >
              Save
            </Button>
          </div>
        </section>
      </div>
    </dialog>
  );
}
