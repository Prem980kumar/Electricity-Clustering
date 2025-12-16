import React from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

const ClusterChart = ({ centroids, clusterCounts, insights, metrics }) => {
    if (!centroids || centroids.length === 0) return null;

    const n_timestamps = centroids[0].length;
    const data = [];

    for (let t = 0; t < n_timestamps; t++) {
        const point = { time: t };
        centroids.forEach((centroid, idx) => {
            point[`Cluster ${idx}`] = centroid[t];
        });
        data.push(point);
    }

    const colors = ['#818cf8', '#34d399', '#fbbf24', '#f87171', '#60a5fa', '#a78bfa'];

    const getClusterDescription = (peakHour) => {
        if (peakHour >= 6 && peakHour < 12) return "Morning Peak";
        if (peakHour >= 12 && peakHour < 17) return "Afternoon Peak";
        if (peakHour >= 17 && peakHour < 22) return "Evening Peak";
        return "Off-Peak / Base Load";
    };

    return (
        <div className="space-y-8">
            {/* Main Chart Section */}
            <div className="bg-white/10 backdrop-blur-md rounded-xl shadow-xl border border-white/10 p-8">
                <h2 className="text-2xl font-bold mb-6 text-gray-100">Cluster Centroids</h2>
                <div className="h-96 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={data}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#374151" vertical={false} />
                            <XAxis
                                dataKey="time"
                                stroke="#9ca3af"
                                tick={{ fill: '#9ca3af' }}
                                label={{ value: 'Time Step', position: 'insideBottomRight', offset: -5, fill: '#9ca3af' }}
                            />
                            <YAxis
                                stroke="#9ca3af"
                                tick={{ fill: '#9ca3af' }}
                                label={{ value: 'Normalized Value', angle: -90, position: 'insideLeft', fill: '#9ca3af' }}
                            />
                            <Tooltip
                                contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151', borderRadius: '0.5rem', color: '#f3f4f6' }}
                                itemStyle={{ color: '#e5e7eb' }}
                            />
                            <Legend wrapperStyle={{ paddingTop: '20px' }} />
                            {centroids.map((_, idx) => (
                                <Line
                                    key={idx}
                                    type="monotone"
                                    dataKey={`Cluster ${idx}`}
                                    stroke={colors[idx % colors.length]}
                                    dot={false}
                                    strokeWidth={3}
                                    activeDot={{ r: 6, strokeWidth: 0 }}
                                />
                            ))}
                        </LineChart>
                    </ResponsiveContainer>
                </div>
            </div>

            {/* Metrics Dashboard */}
            {metrics && (
                <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                    <div className="bg-slate-800/50 p-6 rounded-xl border border-slate-700/50">
                        <h3 className="text-slate-400 text-sm font-semibold uppercase tracking-wider mb-2">Silhouette Score</h3>
                        <div className="flex items-end gap-2">
                            <span className="text-3xl font-bold text-white">{metrics.silhouette_score}</span>
                            <span className="text-sm text-slate-400 mb-1">(-1 to 1)</span>
                        </div>
                        <div className="w-full bg-slate-700 h-2 mt-4 rounded-full overflow-hidden">
                            <div
                                className="bg-blue-500 h-full transition-all duration-500"
                                style={{ width: `${Math.max(0, (metrics.silhouette_score + 1) * 50)}%` }}
                            />
                        </div>
                        <p className="text-xs text-slate-500 mt-2">Higher is better. Measures cluster separation.</p>
                    </div>

                    <div className="bg-slate-800/50 p-6 rounded-xl border border-slate-700/50">
                        <h3 className="text-slate-400 text-sm font-semibold uppercase tracking-wider mb-2">Davies-Bouldin Index</h3>
                        <div className="flex items-end gap-2">
                            <span className="text-3xl font-bold text-white">{metrics.davies_bouldin_score}</span>
                            <span className="text-sm text-slate-400 mb-1">(Lower is better)</span>
                        </div>
                        <p className="text-xs text-slate-500 mt-2">Lower values indicate better clustering.</p>
                    </div>

                    <div className="bg-slate-800/50 p-6 rounded-xl border border-slate-700/50">
                        <h3 className="text-slate-400 text-sm font-semibold uppercase tracking-wider mb-2">Inertia</h3>
                        <div className="flex items-end gap-2">
                            <span className="text-3xl font-bold text-white">{metrics.inertia}</span>
                        </div>
                        <p className="text-xs text-slate-500 mt-2">Sum of squared distances to closest centroid.</p>
                    </div>
                </div>
            )}

            {/* Cluster Insights Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
                {insights && insights.map((insight) => (
                    <div key={insight.cluster_id} className="bg-slate-800/50 p-5 rounded-xl border border-slate-700/50 hover:border-blue-500/30 transition-colors group">
                        <div className="flex items-center justify-between mb-2">
                            <div className="text-sm font-medium text-blue-400 group-hover:text-blue-300 transition-colors">Cluster {insight.cluster_id}</div>
                            <div className="h-2 w-2 rounded-full" style={{ backgroundColor: colors[insight.cluster_id % colors.length] }}></div>
                        </div>
                        <div className="text-3xl font-bold text-gray-100 mb-1">{insight.count}</div>
                        <div className="text-xs text-slate-400 uppercase tracking-wider font-semibold mb-4">Samples</div>

                        <div className="space-y-2 pt-3 border-t border-slate-700/50">
                            <div className="flex justify-between text-sm">
                                <span className="text-slate-400">Type</span>
                                <span className="text-gray-200 font-medium">{getClusterDescription(insight.peak_hour)}</span>
                            </div>
                            <div className="flex justify-between text-sm">
                                <span className="text-slate-400">Peak Hour</span>
                                <span className="text-gray-200 font-mono">{insight.peak_hour}:00</span>
                            </div>
                            <div className="flex justify-between text-sm">
                                <span className="text-slate-400">Compactness</span>
                                <span className="text-gray-200 font-mono">{insight.compactness}</span>
                            </div>
                        </div>
                    </div>
                ))}
                {!insights && Object.entries(clusterCounts).map(([clusterId, count]) => (
                    <div key={clusterId} className="bg-slate-800/50 p-5 rounded-xl border border-slate-700/50 text-center">
                        <div className="text-sm text-blue-400 mb-1">Cluster {clusterId}</div>
                        <div className="text-3xl font-bold text-gray-100">{count}</div>
                        <div className="text-xs text-slate-400 uppercase tracking-wider font-semibold">Samples</div>
                    </div>
                ))}
            </div>
        </div>
    );
};

export default ClusterChart;
