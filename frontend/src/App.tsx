import { useEffect, useState } from "react";
import { MODE, datasetInfo, getHealth, type Health } from "./api";
import PatientsPage from "./pages/PatientsPage";
import PatientPage from "./pages/PatientPage";
import VisitPage from "./pages/VisitPage";
import LearnPage from "./pages/LearnPage";
import AboutPage from "./pages/AboutPage";

type Route =
  | { page: "patients" }
  | { page: "patient"; pid: string }
  | { page: "visit"; pid: string; vid: string }
  | { page: "learn"; section?: string }
  | { page: "about" };

function parse(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  if (parts[0] === "patient" && parts[1] && parts[2] === "visit" && parts[3]) {
    return { page: "visit", pid: parts[1], vid: parts[3] };
  }
  if (parts[0] === "patient" && parts[1]) return { page: "patient", pid: parts[1] };
  if (parts[0] === "learn") return { page: "learn", section: parts[1] };
  if (parts[0] === "about") return { page: "about" };
  return { page: "patients" };
}

export function go(path: string) {
  window.location.hash = path;
}

export default function App() {
  const [route, setRoute] = useState<Route>(() => parse(window.location.hash));
  const [dataset, setDataset] = useState<{ dataset: string; synthetic: boolean } | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthErr, setHealthErr] = useState(false);

  useEffect(() => {
    const onHash = () => {
      setRoute(parse(window.location.hash));
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    datasetInfo().then(setDataset).catch(() => setDataset(null));
    if (MODE === "live") getHealth().then(setHealth).catch(() => setHealthErr(true));
  }, []);

  const nav = [
    { href: "#/", label: "Patients", active: ["patients", "patient", "visit"].includes(route.page) },
    { href: "#/learn", label: "Learn", active: route.page === "learn" },
    { href: "#/about", label: "About", active: route.page === "about" },
  ];

  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="#/">
          <svg viewBox="0 0 32 32" aria-hidden="true">
            <ellipse cx="16" cy="16.5" rx="10.5" ry="11.5" fill="none" stroke="currentColor" strokeWidth="2" />
            <circle cx="19.5" cy="13" r="4" fill="#ff3c5a" />
            <circle cx="19.5" cy="13" r="1.7" fill="#ffc400" />
          </svg>
          <span>BMRI</span>
        </a>
        <nav aria-label="Main">
          {nav.map((n) => (
            <a key={n.href} href={n.href} aria-current={n.active ? "page" : undefined}>
              {n.label}
            </a>
          ))}
        </nav>
        <div className="mode">
          {MODE === "demo" ? (
            <span className={`mode-pill ${dataset?.synthetic ? "is-warn" : ""}`}>
              {dataset?.synthetic ? "Demo with synthetic phantom data" : "Demo"}
            </span>
          ) : (
            <span className={`mode-pill ${health?.model_loaded ? "is-ok" : "is-warn"}`}>
              {healthErr
                ? "Can't reach the BMRI server"
                : health?.model_loaded
                  ? `Live: ${health.model?.name} ${health.model?.version}`
                  : "Live: no model loaded"}
            </span>
          )}
        </div>
      </header>

      <main className="content">
        {route.page === "patients" && <PatientsPage health={health} />}
        {route.page === "patient" && <PatientPage pid={route.pid} />}
        {route.page === "visit" && <VisitPage key={`${route.pid}/${route.vid}`} pid={route.pid} vid={route.vid} />}
        {route.page === "learn" && <LearnPage section={route.section} />}
        {route.page === "about" && <AboutPage />}
      </main>

      <footer className="footer">
        <p>
          BMRI is a research prototype, not a medical device, so please don't use it to make decisions about anyone's
          care. The outlines mark what looks abnormal on MRI, which isn't always living tumor.
        </p>
        {dataset && <p>Scans: {dataset.dataset}. Made by Aarti Raju.</p>}
      </footer>
    </div>
  );
}
