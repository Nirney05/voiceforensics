"use client";

import { createContext, useContext, useRef, type ReactNode } from "react";

// The server never streams uploaded audio back (privacy). The browser keeps the user's own file in
// memory for playback and the waveform view; it is gone on reload.
type Store = {
  put: (audioId: string, file: File) => void;
  get: (audioId: string) => File | undefined;
  remove: (audioId: string) => void;
  clear: () => void;
};

const Ctx = createContext<Store | null>(null);

export function AudioStoreProvider({ children }: { children: ReactNode }) {
  const files = useRef(new Map<string, File>());
  const store: Store = {
    put: (id, f) => void files.current.set(id, f),
    get: (id) => files.current.get(id),
    remove: (id) => void files.current.delete(id),
    clear: () => files.current.clear(),
  };
  return <Ctx.Provider value={store}>{children}</Ctx.Provider>;
}

export function useAudioStore(): Store {
  const s = useContext(Ctx);
  if (!s) throw new Error("AudioStoreProvider missing");
  return s;
}
