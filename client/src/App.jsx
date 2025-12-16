import React, { useState } from 'react';
import Upload from './components/Upload';
import ClusterChart from './components/ClusterChart';
import { Activity } from 'lucide-react';
import './index.css';

function App() {
  const [results, setResults] = useState(null);

  const handleUploadSuccess = (data) => {
    setResults(data);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900 p-8 font-sans text-gray-100">
      <div className="absolute inset-0 bg-[url('https://grainy-gradients.vercel.app/noise.svg')] opacity-20 pointer-events-none"></div>

      <header className="relative z-10 mb-12 text-center max-w-4xl mx-auto pt-10">
        <div className="inline-flex items-center justify-center p-3 bg-blue-500/10 rounded-2xl mb-6 ring-1 ring-blue-500/20 backdrop-blur-sm">
          <Activity className="w-8 h-8 text-blue-400 mr-3" />
          <h1 className="text-4xl font-extrabold text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-indigo-400 tracking-tight">
            Load Curve Clustering
          </h1>
        </div>
        <p className="text-slate-400 text-lg max-w-2xl mx-auto leading-relaxed">
          Optimize industrial energy usage with advanced Shape-Based Time Series Clustering (k-Shape).
        </p>
      </header>

      <main className="relative z-10 max-w-7xl mx-auto pb-20">
        <div className="grid grid-cols-1 gap-12">
          <div className="max-w-2xl mx-auto w-full">
            <Upload onUploadSuccess={handleUploadSuccess} />
          </div>

          {results && (
            <div className="animate-fade-in-up">
              <ClusterChart
                centroids={results.centroids}
                clusterCounts={results.cluster_counts}
                insights={results.insights}
                metrics={results.metrics}
              />
            </div>
          )}
        </div>
      </main>

      <footer className="relative z-10 text-center text-slate-600 pb-8 text-sm">
        <p>© 2025 Energy Optimization Suite. Powered by k-Shape & FastAPI.</p>
      </footer>
    </div>
  );
}

export default App;
