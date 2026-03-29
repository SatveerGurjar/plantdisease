import { PredictionResult } from "@/types/api";
import {
  AlertTriangle,
  Clock,
  Shield,
  Zap,
  Eye,
  AlertCircle,
  DollarSign,
  Activity,
  CheckCircle2,
  Info,
} from "lucide-react";

interface PredictionCardProps {
  prediction: PredictionResult;
  isUnsupported?: boolean;
}

export function PredictionCard({ prediction, isUnsupported = false }: PredictionCardProps) {
  const confidencePct = prediction.confidence * 100;
  const isHealthy = prediction.disease === "None" || prediction.disease?.toLowerCase().includes("healthy");

  const severityBadge = () => {
    switch (prediction.severity) {
      case "low":    return <span className="badge-green"><Shield className="h-3 w-3" /> Low</span>;
      case "medium": return <span className="badge-yellow"><AlertTriangle className="h-3 w-3" /> Medium</span>;
      case "high":   return <span className="badge-red"><AlertCircle className="h-3 w-3" /> High</span>;
      default:       return <span className="badge-gray"><Zap className="h-3 w-3" /> {prediction.severity}</span>;
    }
  };

  const confidenceColor =
    confidencePct >= 80 ? "from-emerald-400 to-emerald-500"
    : confidencePct >= 50 ? "from-amber-400 to-amber-500"
    : "from-red-400 to-red-500";

  const confidenceText =
    confidencePct >= 80 ? "text-emerald-600"
    : confidencePct >= 50 ? "text-amber-600"
    : "text-red-500";

  const confidenceBg =
    confidencePct >= 80 ? "bg-emerald-50 ring-emerald-200/50"
    : confidencePct >= 50 ? "bg-amber-50 ring-amber-200/50"
    : "bg-red-50 ring-red-200/50";

  const formatDate = (ts: string) => new Date(ts).toLocaleString();

  return (
    <div className="space-y-5 animate-fade-in-up">

      {/* ─ Main Result Card ─ */}
      <div className="bg-white rounded-2xl border border-gray-100 overflow-hidden" style={{
        boxShadow: '0 1px 3px rgba(0,0,0,0.02), 0 4px 12px rgba(0,0,0,0.04)',
      }}>
        {/* Top accent gradient */}
        <div className={`h-1 w-full bg-gradient-to-r ${
          isUnsupported ? "from-amber-400 via-orange-400 to-amber-400"
          : isHealthy ? "from-emerald-400 via-green-400 to-teal-400"
          : "from-red-400 via-rose-400 to-red-400"
        }`} />

        <div className="p-6 sm:p-7 space-y-6">

          {/* Unsupported warning */}
          {isUnsupported && (
            <div className="rounded-xl bg-amber-50/80 border border-amber-200/50 p-3.5 flex items-center gap-3">
              <AlertCircle className="h-4 w-4 text-amber-500 shrink-0" />
              <p className="text-amber-800 text-sm font-medium">
                Best guess only — image may be outside our training dataset.
              </p>
            </div>
          )}

          {/* ─ Header row ─ */}
          <div className="flex items-start justify-between gap-4">
            <div className="flex-1 min-w-0">
              <p className="section-label text-gray-400">Detection Result</p>
              <h2 className={`text-2xl font-extrabold mt-1 truncate ${isHealthy ? "text-emerald-700" : "text-gray-900"}`}>
                {prediction.disease === "None" ? `Healthy ${prediction.plant}` : prediction.disease}
              </h2>
              <p className="text-gray-500 text-sm mt-1">
                Plant: <span className="font-semibold text-gray-700">{prediction.plant}</span>
              </p>
            </div>
            <div className="text-right shrink-0">
              <div className={`w-12 h-12 rounded-xl flex items-center justify-center mb-2 ml-auto ${
                isHealthy ? "bg-emerald-50" : "bg-red-50"
              }`}>
                {isHealthy
                  ? <CheckCircle2 className="h-6 w-6 text-emerald-500" />
                  : <AlertTriangle className="h-6 w-6 text-red-400" />
                }
              </div>
              <p className={`text-3xl font-extrabold tracking-tight ${confidenceText}`}>
                {confidencePct.toFixed(1)}%
              </p>
              <p className="text-[11px] text-gray-400 font-medium uppercase tracking-wider">Confidence</p>
            </div>
          </div>

          {/* ─ Confidence bar ─ */}
          <div>
            <div className="flex justify-between text-xs text-gray-500 mb-2">
              <span className="font-medium">Model Confidence</span>
              <span className={`font-semibold ${confidenceText}`}>{confidencePct.toFixed(1)}%</span>
            </div>
            <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full bg-gradient-to-r ${confidenceColor} transition-all duration-1000 ease-out`}
                style={{ width: `${Math.min(confidencePct, 100)}%` }}
              />
            </div>
          </div>

          {/* ─ Meta pills ─ */}
          <div className="flex flex-wrap gap-3">
            <div className={`${confidenceBg} ring-1 rounded-xl px-4 py-3 text-center min-w-[110px]`}>
              <p className="text-[10px] font-semibold uppercase tracking-wider text-gray-400 mb-1.5">Severity</p>
              {severityBadge()}
            </div>
            <div className="bg-gray-50/80 ring-1 ring-gray-200/50 rounded-xl px-4 py-3 text-center flex-1 min-w-[160px]">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-gray-400 mb-1.5">Analysed</p>
              <p className="text-sm font-semibold text-gray-700">
                {prediction.timestamp ? formatDate(prediction.timestamp) : new Date().toLocaleString()}
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* ─ Disease info blocks ─ */}
      {(prediction.symptoms?.length || prediction.causes || prediction.urgency || prediction.economic_impact) && (
        <div className="space-y-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-gray-400 px-1">Disease Information</h3>

          {prediction.symptoms && prediction.symptoms.length > 0 && (
            <div className="rounded-xl bg-blue-50/60 border border-blue-100/50 p-5">
              <h4 className="font-bold text-blue-900 mb-3 flex items-center gap-2 text-sm">
                <div className="w-6 h-6 rounded-lg bg-blue-100 flex items-center justify-center"><Eye className="h-3.5 w-3.5 text-blue-600" /></div>
                Symptoms to Look For
              </h4>
              <ul className="space-y-2">
                {prediction.symptoms.map((s, i) => (
                  <li key={i} className="flex items-start gap-2.5 text-blue-800 text-sm">
                    <span className="w-1.5 h-1.5 rounded-full bg-blue-400 mt-1.5 shrink-0" />{s}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {prediction.causes && prediction.causes.trim() && (
            <div className="rounded-xl bg-amber-50/60 border border-amber-100/50 p-5">
              <h4 className="font-bold text-amber-900 mb-2 flex items-center gap-2 text-sm">
                <div className="w-6 h-6 rounded-lg bg-amber-100 flex items-center justify-center"><AlertCircle className="h-3.5 w-3.5 text-amber-600" /></div>
                What Causes This
              </h4>
              <p className="text-amber-800 text-sm leading-relaxed">{prediction.causes}</p>
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {prediction.urgency && prediction.urgency.trim() && (
              <div className="rounded-xl bg-red-50/60 border border-red-100/50 p-5">
                <h4 className="font-bold text-red-900 mb-2 flex items-center gap-2 text-sm">
                  <div className="w-6 h-6 rounded-lg bg-red-100 flex items-center justify-center"><Activity className="h-3.5 w-3.5 text-red-600" /></div>
                  Urgency
                </h4>
                <p className="text-red-800 text-sm leading-relaxed">{prediction.urgency}</p>
              </div>
            )}
            {prediction.economic_impact && prediction.economic_impact.trim() && (
              <div className="rounded-xl bg-violet-50/60 border border-violet-100/50 p-5">
                <h4 className="font-bold text-violet-900 mb-2 flex items-center gap-2 text-sm">
                  <div className="w-6 h-6 rounded-lg bg-violet-100 flex items-center justify-center"><DollarSign className="h-3.5 w-3.5 text-violet-600" /></div>
                  Economic Impact
                </h4>
                <p className="text-violet-800 text-sm leading-relaxed">{prediction.economic_impact}</p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* ─ Treatment blocks ─ */}
      {(prediction.treatment?.chemical || prediction.treatment?.cultural || prediction.treatment?.preventive) && (
        <div className="space-y-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-gray-400 px-1">Treatment Plan</h3>

          {prediction.treatment?.chemical && prediction.treatment.chemical.trim() && (
            <div className="rounded-xl bg-blue-50/60 border border-blue-100/50 p-5">
              <h4 className="font-bold text-blue-900 mb-2 flex items-center gap-2 text-sm">
                <div className="w-6 h-6 rounded-lg bg-blue-100 flex items-center justify-center"><Zap className="h-3.5 w-3.5 text-blue-600" /></div>
                Chemical Treatment
              </h4>
              <p className="text-blue-800 text-sm leading-relaxed">{prediction.treatment.chemical}</p>
            </div>
          )}

          {prediction.treatment?.cultural && prediction.treatment.cultural.trim() && (
            <div className="rounded-xl bg-emerald-50/60 border border-emerald-100/50 p-5">
              <h4 className="font-bold text-emerald-900 mb-2 flex items-center gap-2 text-sm">
                <div className="w-6 h-6 rounded-lg bg-emerald-100 flex items-center justify-center"><Shield className="h-3.5 w-3.5 text-emerald-600" /></div>
                Cultural Practices
              </h4>
              <p className="text-emerald-800 text-sm leading-relaxed">{prediction.treatment.cultural}</p>
            </div>
          )}

          {prediction.treatment?.preventive && prediction.treatment.preventive.trim() && (
            <div className="rounded-xl bg-amber-50/60 border border-amber-100/50 p-5">
              <h4 className="font-bold text-amber-900 mb-2 flex items-center gap-2 text-sm">
                <div className="w-6 h-6 rounded-lg bg-amber-100 flex items-center justify-center"><Clock className="h-3.5 w-3.5 text-amber-600" /></div>
                Prevention
              </h4>
              <p className="text-amber-800 text-sm leading-relaxed">{prediction.treatment.preventive}</p>
            </div>
          )}
        </div>
      )}

      {/* ─ Disclaimer ─ */}
      <div className="rounded-xl bg-gray-50/80 border border-gray-100 p-4 flex items-start gap-3">
        <Info className="h-4 w-4 text-gray-400 shrink-0 mt-0.5" />
        <p className="text-xs text-gray-500 leading-relaxed">
          AI-generated recommendations. For severe or commercial-scale cases, consult qualified agronomists or local extension services.
        </p>
      </div>
    </div>
  );
}
