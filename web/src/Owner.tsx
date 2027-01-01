import { notify } from "./Toast";
import { useEffect, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { Layers, UserRound, LogOut, LockKeyhole, X } from "lucide-react";
import { api, sessionToken, lock } from "./api";

export function Gate({
  children,
}: {
  children: (configured: boolean) => ReactNode;
}) {
  const { t, i18n } = useTranslation();
  const [state, set] = useState<
    "local" | "owner" | "login" | "loading" | "failed" | "blocked"
  >("loading");
  const [message, show] = useState("");
  const [busy, wait] = useState(false);
  const [temporary, mark] = useState<string | null>(null);
  // Browsers can restore even a session cookie after a restart. A tab marker
  // permits reloads; a shared Web Lock (HTTPS/localhost) or BroadcastChannel
  // (home LAN HTTP) lets another live tab join.
  useEffect(() => {
    if (!temporary) return;
    if (navigator.locks) {
      let release = () => {};
      const held = new Promise<void>((resolve) => {
        release = resolve;
      });
      void navigator.locks.request(
        "dh-" + temporary,
        { mode: "shared" },
        () => held,
      );
      return () => release();
    }
    if (typeof BroadcastChannel !== "undefined") {
      const ch = new BroadcastChannel("dh-" + temporary);
      ch.onmessage = (e) => {
        if (e.data === "ping") ch.postMessage("pong");
      };
      return () => ch.close();
    }
  }, [temporary]);
  async function check(justSignedIn = false) {
    try {
      const r = await api("/api/auth", { signal: AbortSignal.timeout(6000) });
      if (r.status === 403) {
        set("blocked");
        return;
      }
      if (!r.ok) throw Error();
      const s = await r.json();
      sessionToken(s.csrf);
      if (s.temporary) {
        if (!justSignedIn && sessionStorage.getItem("dh-tab") !== s.temporary) {
          let hasPeer = false;
          if (navigator.locks) {
            const peers = await navigator.locks.query();
            hasPeer = !!peers.held?.some(
              (entry) => entry.name === "dh-" + s.temporary,
            );
          } else if (typeof BroadcastChannel !== "undefined") {
            hasPeer = await new Promise<boolean>((resolve) => {
              const ch = new BroadcastChannel("dh-" + s.temporary);
              const timer = window.setTimeout(() => {
                ch.close();
                resolve(false);
              }, 150);
              ch.onmessage = (e) => {
                if (e.data === "pong") {
                  window.clearTimeout(timer);
                  ch.close();
                  resolve(true);
                }
              };
              ch.postMessage("ping");
            });
          }
          if (!hasPeer) {
            await api("/api/auth/logout", { method: "POST" });
            lock();
            return;
          }
        }
        sessionStorage.setItem("dh-tab", s.temporary);
      }
      mark(s.temporary);

      set(!s.configured ? "local" : s.authenticated ? "owner" : "login");
    } catch {
      set("failed");
    }
  }
  useEffect(() => {
    function locked() {
      mark(null);
      sessionStorage.removeItem("dh-tab");
      sessionToken(null);
      show("");
      set("login");
    }
    function restored(e: PageTransitionEvent) {
      if (e.persisted) void check();
    }
    window.addEventListener("dh-lock", locked);
    window.addEventListener("pageshow", restored);
    void check();
    return () => {
      window.removeEventListener("dh-lock", locked);
      window.removeEventListener("pageshow", restored);
    };
  }, []);
  if (state === "owner" || state === "local")
    return children(state === "owner");
  return (
    <main className="signin">
      <form
        method="post"
        onSubmit={async (e) => {
          e.preventDefault();
          const form = e.currentTarget;
          const fields = new FormData(form);
          wait(true);
          show("");
          try {
            const r = await api("/api/auth/login", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                password: fields.get("password"),
                remember: fields.has("remember"),
              }),
            });
            if (r.ok) {
              form.reset();
              await check(true);
            } else
              show(
                r.status === 429
                  ? "limited"
                  : r.status === 401
                    ? "badPassword"
                    : "failed",
              );
          } catch {
            show("failed");
          } finally {
            wait(false);
          }
        }}
      >
        <div className="heading">
          <h1>
            <span>
              <Layers />
            </span>
            DiffusionHub
          </h1>
          <button
            type="button"
            className="link"
            onClick={() =>
              i18n.changeLanguage(i18n.language === "ru" ? "en" : "ru")
            }
          >
            {i18n.language === "ru" ? "EN" : "RU"}
          </button>
        </div>
        {state === "login" ? (
          <>
            <label>
              {t("password")}
              <input
                type="password"
                autoComplete="current-password"
                name="password"
                maxLength={1024}
                required
                autoFocus
              />
            </label>
            <label>
              <input type="checkbox" name="remember" />
              {t("remember")}
            </label>
            {message && (
              <small role="alert" className="warning">
                {t(message)}
              </small>
            )}
            <button disabled={busy} className="generate">
              <LockKeyhole />
              {t("signIn")}
            </button>
          </>
        ) : (
          <>
            <p>{t(state)}</p>
            {state !== "loading" && (
              <button type="button" className="link" onClick={() => check()}>
                {t("retry")}
              </button>
            )}
          </>
        )}
      </form>
    </main>
  );
}

type Session = {
  id: string;
  device: string;
  current: boolean;
  remembered: number;
  expires: number;
  created: number;
};

export function Account({
  configured,
  open,
  toggle,
}: {
  configured: boolean;
  open: boolean;
  toggle: (v: boolean) => void;
}) {
  const { t, i18n } = useTranslation();

  const [sessions, set] = useState<Session[]>([]);
  const [error, fail] = useState(false);
  async function load() {
    try {
      const r = await api("/api/auth/sessions");
      if (!r.ok) throw Error();
      set(await r.json());
      fail(false);
    } catch {
      fail(true);
      notify(t("failed"), true);
    }
  }
  async function remove(id?: string) {
    try {
      const r = await api(
        id ? "/api/auth/sessions/" + id : "/api/auth/logout",
        { method: id ? "DELETE" : "POST" },
      );
      if (!r.ok) throw Error();
      if (id) {
        notify(t("updatedToast"));
        await load();
      } else {
        sessionStorage.removeItem("dh-tab");
        lock();
      }
    } catch {
      fail(true);
      notify(t("failed"), true);
    }
  }
  return (
    <div
      className="account"
      onKeyDown={(e) => {
        if (e.key === "Escape") toggle(false);
      }}
    >
      <button
        className="icon"
        title={t("account")}
        aria-label={t("account")}
        aria-expanded={open}
        onClick={() => {
          if (!open && configured) void load();
          toggle(!open);
        }}
      >
        <UserRound />
      </button>
      {open && (
        <section className="card sessionList">
          <div className="heading">
            <h2>{t("account")}</h2>
            <button
              className="icon"
              title={t("close")}
              onClick={() => toggle(false)}
            >
              <X />
            </button>
          </div>
          {!configured ? (
            <p>
              {t("loopback")}{" "}
              <code>uv run --locked python -m backend.password</code>
            </p>
          ) : (
            <>
              {sessions.map((s) => (
                <div key={s.id} className="device">
                  <div>
                    <strong>{s.device}</strong> {s.current && t("current")}
                    <small>
                      {new Date(s.created * 1000).toLocaleString(i18n.language)}
                    </small>
                    <small>
                      {t("expires")}{" "}
                      {new Date(s.expires * 1000).toLocaleString(i18n.language)}
                    </small>
                  </div>
                  {!s.current && (
                    <button className="link" onClick={() => remove(s.id)}>
                      {t("revoke")}
                    </button>
                  )}
                </div>
              ))}
              {error && (
                <p role="alert" className="warning">
                  {t("failed")}
                </p>
              )}
              <button className="link" onClick={() => remove()}>
                <LogOut />
                {t("logout")}
              </button>
            </>
          )}
        </section>
      )}
    </div>
  );
}
