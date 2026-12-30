import { lazy, StrictMode, Suspense, useEffect, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";

// Each page is its own chunk: the landing page never downloads the viewer's
// 3D code and vice versa.
const App = lazy(() => import("./App.tsx"));
const Landing = lazy(() => import("./pages/landing/Landing.tsx").then((m) => ({ default: m.Landing })));
const ClinicalPage = lazy(() => import("./pages/clinical/ClinicalPage.tsx").then((m) => ({ default: m.ClinicalPage })));
const ComparePage = lazy(() =>
  import("./pages/clinical/compare/ComparePage.tsx").then((m) => ({ default: m.ComparePage })),
);
const ReportPage = lazy(() => import("./pages/report/ReportPage.tsx").then((m) => ({ default: m.ReportPage })));

// Five real destinations, no router dependency: the landing page at "/",
// the precomputed-case viewer at "/app" (unchanged), the live clinical
// upload page at "/clinical", the comparison of two studies at
// "/clinical/compare/{job_a}/{job_b}", and the plain-language report - at
// "/report/{case_id}" for a research case and "/report/job/{job_id}" for a
// clinical job (same page, different source). Plain pathname + pushState so
// all of them are real, bookmarkable, back-button-safe URLs - see
// Landing.tsx's ViewerLink, which navigates the same way, and
// ClinicalPage's own back-to-landing link.
const JOB_REPORT_PREFIX = "/report/job/";
function Root() {
  const [path, setPath] = useState(window.location.pathname);

  useEffect(() => {
    const onPopState = () => setPath(window.location.pathname);
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  let page: ReactNode;
  if (path === "/app") page = <App />;
  else if (path === "/clinical") page = <ClinicalPage />;
  else if (path.startsWith("/clinical/compare/")) page = <ComparePage key={path} path={path} />;
  else if (path.startsWith(JOB_REPORT_PREFIX))
    page = <ReportPage source={{ kind: "job", id: decodeURIComponent(path.slice(JOB_REPORT_PREFIX.length)) }} />;
  else if (path.startsWith("/report/"))
    page = <ReportPage source={{ kind: "case", id: decodeURIComponent(path.slice("/report/".length)) }} />;
  else page = <Landing />;
  return (
    <Suspense
      fallback={
        <div className="flex h-screen items-center justify-center bg-surface-page text-sm text-text-dim">Loading…</div>
      }
    >
      {page}
    </Suspense>
  );
}

const container = document.getElementById("root");
if (!container) {
  throw new Error("Root element #root not found.");
}

createRoot(container).render(
  <StrictMode>
    <Root />
  </StrictMode>,
);
