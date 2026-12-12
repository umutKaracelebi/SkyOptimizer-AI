import { lazy, Suspense } from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';

const HomePage = lazy(() => import('@/pages/HomePage'));
const OptimizerPage = lazy(() => import('@/pages/OptimizerPage'));
const AboutPage = lazy(() => import('@/pages/AboutPage'));

function PageLoader() {
  return (
    <div className="dark min-h-screen bg-[hsl(224,71%,4%)] flex items-center justify-center">
      <div className="flex flex-col items-center gap-3 font-mono">
        <div className="w-8 h-8 rounded-full border-2 border-cyan-500/20 border-t-cyan-400 animate-spin" />
        <span className="text-[10px] text-cyan-500/60 tracking-widest">YÜKLENİYOR</span>
      </div>
    </div>
  );
}

function App() {
  return (
    <Router>
      <div className="dark">
        <Suspense fallback={<PageLoader />}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/optimizer" element={<OptimizerPage />} />
            <Route path="/about" element={<AboutPage />} />
          </Routes>
        </Suspense>
      </div>
    </Router>
  );
}

export default App;
