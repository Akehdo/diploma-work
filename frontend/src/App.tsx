import { useEffect, useState } from "react";
import SlideList from "./components/SlideList";
import SlideViewer from "./components/SlideViewer";

// Minimal hash routing: #/ -> slide list, #/slides/<id> -> viewer.
function useHashRoute(): string {
  const [hash, setHash] = useState(window.location.hash);
  useEffect(() => {
    const onChange = () => setHash(window.location.hash);
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return hash;
}

export default function App() {
  const hash = useHashRoute();
  const match = hash.match(/^#\/slides\/([0-9a-f]+)$/);

  return (
    <div className="app">
      <header className="topbar">
        <a href="#/" className="brand">IHC WSI</a>
        <span className="muted">ER · PR · HER2 · Ki-67</span>
      </header>
      {match ? <SlideViewer key={match[1]} slideId={match[1]} /> : <SlideList />}
    </div>
  );
}
