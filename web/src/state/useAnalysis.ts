import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { collect, type Candidate, type InputFile, type Rejected } from "../lib/files";
import { fetchManifest, type ModelManifest, type Mode } from "../lib/manifest";
import { assess, type Assessment } from "../lib/postprocess";
import type { ReadyInfo } from "../lib/protocol";
import { InferenceClient } from "../lib/workerClient";
import { readZip, ZipError } from "../lib/zip";

export interface ItemResult extends Assessment {
  probsRaw: number[];
  ms: number;
}

export type ModelState =
  | { status: "loading" }
  | { status: "ready"; info: ReadyInfo }
  | { status: "error"; message: string };

export interface Progress {
  done: number;
  total: number;
  startedAt: number;
  msSum: number;
}

export type Phase = "idle" | "loaded" | "processing" | "done";

// Un único worker por pestaña: el modelo se carga una vez y sobrevive a «Nueva carga».
let sharedClient: InferenceClient | null = null;
function getClient(): InferenceClient {
  sharedClient ??= new InferenceClient();
  return sharedClient;
}

export function useAnalysis() {
  const [manifest, setManifest] = useState<ModelManifest | null>(null);
  const [model, setModel] = useState<ModelState>({ status: "loading" });
  const [accepted, setAccepted] = useState<InputFile[]>([]);
  const [rejected, setRejected] = useState<Rejected[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const [reading, setReading] = useState(false);
  const [results, setResults] = useState<Map<string, ItemResult>>(new Map());
  const [progress, setProgress] = useState<Progress | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [cancelled, setCancelled] = useState(false);
  const [mode, setMode] = useState<Mode>("alta_sensibilidad");
  const thumbs = useRef(new Map<string, string>());
  const jobRef = useRef<number | null>(null);
  const acceptedRef = useRef<InputFile[]>([]);
  acceptedRef.current = accepted;

  useEffect(() => {
    let alive = true;
    fetchManifest()
      .then((m) => {
        if (!alive) return;
        setManifest(m);
        setMode(m.default_mode);
      })
      .catch((e: Error) => alive && setModel({ status: "error", message: e.message }));
    getClient()
      .whenReady()
      .then(
        (info) => alive && setModel({ status: "ready", info }),
        (e: Error) => alive && setModel({ status: "error", message: e.message }),
      );
    return () => {
      alive = false;
    };
  }, []);

  // Libera las miniaturas al desmontar.
  useEffect(() => () => revokeAll(thumbs.current), []);

  const thumbUrl = useCallback((f: InputFile) => {
    let u = thumbs.current.get(f.id);
    if (!u) {
      u = URL.createObjectURL(f.file);
      thumbs.current.set(f.id, u);
    }
    return u;
  }, []);

  const addCandidates = useCallback((cands: Candidate[], extraRejected: Rejected[] = []) => {
    const r = collect(cands, acceptedRef.current);
    if (r.limitError) {
      setNotice(`${r.limitError} No se agregaron estas imágenes.`);
      setRejected((prev) => [...prev, ...extraRejected, ...r.rejected]);
      return;
    }
    setNotice(null);
    setAccepted((prev) => [...prev, ...r.accepted]);
    setRejected((prev) => [...prev, ...extraRejected, ...r.rejected]);
    if (r.accepted.length || r.rejected.length || extraRejected.length) setPhase((p) => (p === "idle" ? "loaded" : p));
  }, []);

  const addZips = useCallback(
    async (zips: File[]) => {
      setReading(true);
      try {
        for (const z of zips) {
          try {
            const r = await readZip(z);
            addCandidates(r.candidates, r.rejected);
          } catch (e) {
            const msg = e instanceof ZipError ? e.message : `No se pudo leer «${z.name}».`;
            setRejected((prev) => [...prev, { name: z.name, relativePath: z.name, origin: "zip", reason: "zip", detail: msg }]);
            setNotice(msg);
            setPhase((p) => (p === "idle" ? "loaded" : p));
          }
        }
      } finally {
        setReading(false);
      }
    },
    [addCandidates],
  );

  const pending = useMemo(() => accepted.filter((f) => !results.has(f.id)), [accepted, results]);

  const process = useCallback(() => {
    if (!manifest || model.status !== "ready") return;
    const items = acceptedRef.current.filter((f) => !results.has(f.id));
    if (!items.length) return;
    const T = manifest.temperature;
    const low = manifest.low_confidence_below;
    const byId = new Map(items.map((f) => [f.id, f]));
    setPhase("processing");
    setCancelled(false);
    setProgress({ done: 0, total: items.length, startedAt: performance.now(), msSum: 0 });
    const { jobId, done } = getClient().process(
      items.map((f) => ({ id: f.id, file: f.file })),
      {
        onProgress: (d, total) => setProgress((p) => (p ? { ...p, done: d, total } : p)),
        onResult: (id, probs, ms) => {
          setResults((prev) => new Map(prev).set(id, { ...assess(probs, T, low), probsRaw: probs, ms }));
          setProgress((p) => (p ? { ...p, msSum: p.msSum + ms } : p));
        },
        onItemError: (id, reason, message) => {
          const f = byId.get(id);
          if (!f) return;
          setAccepted((prev) => prev.filter((x) => x.id !== id));
          setRejected((prev) => [
            ...prev,
            { name: f.name, relativePath: f.relativePath, origin: f.origin, reason: reason === "decode" ? "decode" : "process", detail: message },
          ]);
        },
      },
    );
    jobRef.current = jobId;
    done.then((wasCancelled) => {
      if (jobRef.current !== jobId) return;
      jobRef.current = null;
      setCancelled(wasCancelled);
      setPhase("done");
    });
  }, [manifest, model.status, results]);

  const cancel = useCallback(() => {
    if (jobRef.current !== null) getClient().cancel(jobRef.current);
  }, []);

  const reset = useCallback(() => {
    if (jobRef.current !== null) getClient().cancel(jobRef.current);
    jobRef.current = null;
    revokeAll(thumbs.current);
    setAccepted([]);
    setRejected([]);
    setResults(new Map());
    setProgress(null);
    setNotice(null);
    setCancelled(false);
    setPhase("idle");
  }, []);

  const preview = useCallback((file: Blob) => getClient().preview(file), []);

  return {
    manifest,
    model,
    accepted,
    rejected,
    notice,
    reading,
    results,
    progress,
    phase,
    cancelled,
    mode,
    setMode,
    pending,
    thumbUrl,
    addCandidates,
    addZips,
    process,
    cancel,
    reset,
    preview,
  };
}

function revokeAll(m: Map<string, string>) {
  for (const u of m.values()) URL.revokeObjectURL(u);
  m.clear();
}

export type Analysis = ReturnType<typeof useAnalysis>;
