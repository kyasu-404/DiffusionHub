import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import i18n from "i18next";
import { X, CheckCircle, AlertTriangle } from "lucide-react";

type Notice = {
  id: number;
  message: string;
  error: boolean;
  label?: string;
  action?: () => void;
};
let serial = 0;
export function notify(
  message: string,
  error = false,
  label?: string,
  action?: () => void,
) {
  window.dispatchEvent(
    new CustomEvent<Notice>("dh-toast", {
      detail: { id: ++serial, message, error, label, action },
    }),
  );
}

export function Toasts() {
  const { t } = useTranslation();
  const [list, set] = useState<Notice[]>([]);
  function remove(id: number) {
    set((old) => old.filter((n) => n.id !== id));
  }
  useEffect(() => {
    const timers = new Set<number>();
    function receive(event: Event) {
      const n = (event as CustomEvent<Notice>).detail;
      set((old) => [n, ...old]);
      if (!n.error) {
        const timer = window.setTimeout(() => {
          remove(n.id);
          timers.delete(timer);
        }, 4800);
        timers.add(timer);
      }
    }
    window.addEventListener("dh-toast", receive);
    return () => {
      window.removeEventListener("dh-toast", receive);
      timers.forEach((id) => clearTimeout(id));
    };
  }, []);
  return (
    <div className="notices">
      {list.map((n) => (
        <div key={n.id} role={n.error ? "alert" : "status"}>
          {n.error ? (
            <AlertTriangle color="var(--warn)" />
          ) : (
            <CheckCircle color="var(--green)" />
          )}
          <span>{n.message}</span>
          {n.action && (
            <button
              className="link"
              onClick={() => {
                remove(n.id);
                n.action?.();
              }}
            >
              {n.label}
            </button>
          )}
          <button
            className="icon"
            aria-label={t("close")}
            onClick={() => remove(n.id)}
          >
            <X />
          </button>
        </div>
      ))}
    </div>
  );
}

export async function copyText(value: string, isSeed = false) {
  try {
    if (navigator.clipboard) await navigator.clipboard.writeText(value);
    else {
      const field = document.createElement("textarea");
      field.style.position = "fixed";
      field.style.opacity = "0";
      field.value = value;
      document.body.append(field);
      try {
        field.select();
        if (!document.execCommand("copy")) throw Error();
      } finally {
        field.remove();
      }
    }
    notify(i18n.t(isSeed ? "seedCopied" : "promptCopied"));
  } catch {
    notify(i18n.t("copyFailed"), true);
  }
}
