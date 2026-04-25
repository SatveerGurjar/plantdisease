import { useCallback, useState } from "react";
import { useDropzone } from "react-dropzone";
import { useMutation } from "@tanstack/react-query";
import {
  AlertCircle, CheckCircle, XCircle,
  Leaf, Microscope, FlaskConical, RefreshCw, ImagePlus, Sparkles,
  Upload, ArrowRight, Zap, Shield, Clock, ChevronRight,
} from "lucide-react";
import { predict } from "@/services/api";
import { PredictionResult } from "@/types/api";
import { PredictionCard } from "@/components/PredictionCard";

const PLANTS = [
  { name: "Apple", emoji: "🍎" },
  { name: "Corn", emoji: "🌽" },
  { name: "Grape", emoji: "🍇" },
  { name: "Potato", emoji: "🥔" },
  { name: "Tomato", emoji: "🍅" },
];

const STEPS = [
  { num: "01", label: "Preprocessing image", icon: ImagePlus },
  { num: "02", label: "Running AI model", icon: Zap },
  { num: "03", label: "Generating report", icon: FlaskConical },
];

export function HomePage() {
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string>("");
  const [isUnsupported, setIsUnsupported] = useState(false);
  const [isScene, setIsScene] = useState(false);
  const [showNotPlantPopup, setShowNotPlantPopup] = useState(false);
  const [showUnsupportedPopup, setShowUnsupportedPopup] = useState(false);
  const [showScenePopup, setShowScenePopup] = useState(false);
  const [sceneMessage, setSceneMessage] = useState("");
  const [unsupportedInfo, setUnsupportedInfo] = useState<{
    score: number;
    bestGuess: string;
    message: string;
    isOutdoor: boolean;
    isOod: boolean;
  } | null>(null);

  const mutation = useMutation({
    mutationFn: predict,
    onSuccess: (data: any) => {
      if (data.scene_warning) {
        setSceneMessage(data.scene_message || "");
        setIsScene(true);
        setShowScenePopup(true);
        setPrediction(data);
      } else if (data.unsupported_plant) {
        const msg: string = data.unsupported_message || '';
        setUnsupportedInfo({
          score: data.best_guess_score || 0,
          bestGuess: data.best_guess || "Unknown",
          message: msg,
          isOutdoor: msg.toLowerCase().includes('outdoor'),
          isOod: data.is_ood || false,
        });
        setIsUnsupported(true);
        setShowUnsupportedPopup(true);
        setPrediction(data);
      } else {
        setIsUnsupported(false);
        setPrediction(data);
      }
    },
    onError: (error: any) => {
      const message = error?.message || "";
      if (message.includes("NOT_A_PLANT")) {
        setShowNotPlantPopup(true);
      }
      console.error("Prediction error:", error);
    },
  });

  const onDrop = useCallback(
    (acceptedFiles: File[]) => {
      const file = acceptedFiles[0];
      if (file) {
        const url = URL.createObjectURL(file);
        setPreviewUrl(url);
        setFileName(file.name);
        setPrediction(null);
        setIsUnsupported(false);
        setIsScene(false);
        setShowNotPlantPopup(false);
        setShowUnsupportedPopup(false);
        setShowScenePopup(false);
        setSceneMessage("");
        setUnsupportedInfo(null);
        mutation.mutate(file);
      }
    },
    [mutation]
  );

  const handleReset = () => {
    setPrediction(null);
    setPreviewUrl(null);
    setFileName("");
    setIsUnsupported(false);
    setIsScene(false);
    setShowNotPlantPopup(false);
    setShowUnsupportedPopup(false);
    setShowScenePopup(false);
    setSceneMessage("");
    setUnsupportedInfo(null);
    mutation.reset();
  };

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { "image/*": [".png", ".jpg", ".jpeg", ".webp"] },
    multiple: false,
    maxSize: 10 * 1024 * 1024,
  });

  const showResults = prediction && !mutation.isPending;
  const showAnalyzing = mutation.isPending;

  return (
    <div className="min-h-screen">

      {/* ══════════════════════════════════════════════════
          HERO — Dark, premium, Vercel-style
          ══════════════════════════════════════════════════ */}
      <section className="relative overflow-hidden bg-gray-950">
        {/* Background effects */}
        <div className="absolute inset-0">
          <div className="absolute inset-0 bg-[radial-gradient(ellipse_80%_50%_at_50%_-20%,rgba(34,197,94,0.12),transparent_70%)]" />
          <div className="absolute inset-0 bg-[radial-gradient(ellipse_50%_80%_at_100%_50%,rgba(59,130,246,0.06),transparent_60%)]" />
          <div className="absolute bottom-0 left-0 right-0 h-px bg-gradient-to-r from-transparent via-emerald-500/20 to-transparent" />
          {/* Grid overlay */}
          <div className="absolute inset-0 opacity-[0.03]" style={{
            backgroundSize: '60px 60px',
            backgroundImage: 'linear-gradient(to right, white 1px, transparent 1px), linear-gradient(to bottom, white 1px, transparent 1px)',
          }} />
        </div>

        <div className="relative container py-20 sm:py-28 lg:py-32">
          <div className="max-w-4xl mx-auto text-center space-y-8">
            {/* Badge */}
            <div className="animate-fade-in-up inline-flex items-center gap-2 bg-white/[0.06] border border-white/[0.08] text-emerald-400 text-xs font-medium tracking-wider uppercase px-4 py-2 rounded-full backdrop-blur-sm">
              <span className="relative flex h-2 w-2">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-400"></span>
              </span>
              AI-Powered Plant Diagnosis
            </div>

            {/* Headline */}
            <h1 className="animate-fade-in-up-delay text-4xl sm:text-5xl lg:text-6xl font-extrabold text-white leading-[1.1] tracking-tight">
              Detect plant diseases{" "}
              <br className="hidden sm:block" />
              <span className="bg-gradient-to-r from-emerald-400 via-green-300 to-teal-400 bg-clip-text text-transparent">
                in seconds, not days
              </span>
            </h1>

            {/* Subtitle */}
            <p className="animate-fade-in-up-delay-2 text-gray-400 text-base sm:text-lg max-w-2xl mx-auto leading-relaxed">
              Upload a leaf photo and get instant AI diagnosis with confidence scores
              and expert treatment plans. Powered by deep learning trained on 30,000+ images.
            </p>

            {/* Plant pills */}
            <div className="animate-fade-in-up-delay-3 flex flex-wrap justify-center gap-2 pt-2">
              {PLANTS.map(({ name, emoji }) => (
                <span key={name} className="inline-flex items-center gap-1.5 bg-white/[0.05] border border-white/[0.08] text-gray-300 text-sm font-medium px-4 py-1.5 rounded-full hover:bg-white/[0.08] hover:text-white transition-all duration-300 cursor-default">
                  <span className="text-base">{emoji}</span> {name}
                </span>
              ))}
            </div>

            {/* Stats row */}
            <div className="animate-fade-in-up-delay-3 flex flex-wrap justify-center gap-8 sm:gap-12 pt-6">
              {[
                { value: "25+", label: "Diseases" },
                { value: "<2s", label: "Detection" },
                { value: "30K+", label: "Images Trained" },
                { value: "Free", label: "No Signup" },
              ].map(({ value, label }) => (
                <div key={label} className="text-center">
                  <p className="text-xl sm:text-2xl font-bold text-white">{value}</p>
                  <p className="text-xs text-gray-500 mt-0.5">{label}</p>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Bottom gradient fade */}
        <div className="absolute bottom-0 left-0 right-0 h-24 bg-gradient-to-t from-[#fafafa] to-transparent" />
      </section>

      {/* ══════════════════════════════════════════════════
          MAIN CONTENT
          ══════════════════════════════════════════════════ */}
      <div className="container py-12 sm:py-16">
        <div className="max-w-6xl mx-auto">

          {/* ── Upload / Analyzing Panel ──────────────── */}
          {!showResults && (
            <div className="-mt-20 relative z-10 mb-12 animate-fade-in-up">
              {!previewUrl ? (
                /* ─ Premium Drop Zone ─ */
                <div className="max-w-3xl mx-auto">
                  <div
                    {...getRootProps()}
                    className={`group relative rounded-2xl transition-all duration-500 cursor-pointer overflow-hidden ${
                      isDragActive
                        ? "scale-[1.01]"
                        : ""
                    }`}
                  >
                    {/* Animated border glow */}
                    <div className={`absolute -inset-[1px] rounded-2xl transition-opacity duration-500 ${
                      isDragActive
                        ? "opacity-100"
                        : "opacity-0 group-hover:opacity-100"
                    }`} style={{
                      background: 'conic-gradient(from 0deg, #22c55e, #3b82f6, #a855f7, #22c55e)',
                      filter: 'blur(4px)',
                    }} />

                    {/* Card content */}
                    <div className={`relative rounded-2xl p-10 sm:p-14 text-center transition-all duration-300 ${
                      isDragActive
                        ? "bg-emerald-50/90 backdrop-blur-xl"
                        : "bg-white/90 backdrop-blur-xl"
                    }`} style={{
                      boxShadow: isDragActive
                        ? '0 20px 60px rgba(34, 197, 94, 0.15), 0 8px 20px rgba(0,0,0,0.06)'
                        : '0 8px 30px rgba(0,0,0,0.06), 0 1px 3px rgba(0,0,0,0.04)',
                    }}>
                      <input {...getInputProps()} />
                      <div className="flex flex-col items-center gap-5">
                        {/* Icon */}
                        <div className={`relative transition-all duration-500 ${isDragActive ? "scale-110" : "group-hover:scale-105"}`}>
                          <div className="absolute -inset-3 bg-gradient-to-br from-emerald-400/20 to-teal-400/20 rounded-3xl blur-xl opacity-0 group-hover:opacity-100 transition-opacity duration-500" />
                          <div className={`relative w-20 h-20 rounded-2xl flex items-center justify-center transition-all duration-300 ${
                            isDragActive
                              ? "bg-gradient-to-br from-emerald-400 to-green-500 shadow-lg shadow-emerald-500/25"
                              : "bg-gray-100 group-hover:bg-gradient-to-br group-hover:from-emerald-400 group-hover:to-green-500 group-hover:shadow-lg group-hover:shadow-emerald-500/25"
                          }`}>
                            <Upload className={`h-8 w-8 transition-all duration-300 ${
                              isDragActive
                                ? "text-white"
                                : "text-gray-400 group-hover:text-white"
                            }`} />
                          </div>
                        </div>

                        {/* Text */}
                        <div className="space-y-2">
                          <p className="text-xl sm:text-2xl font-bold text-gray-900">
                            {isDragActive ? "Drop your leaf photo" : "Upload a leaf photo"}
                          </p>
                          <p className="text-gray-500 text-sm">
                            Drag & drop or click to browse from your device
                          </p>
                        </div>

                        {/* Format tags */}
                        <div className="flex items-center gap-2 text-xs text-gray-400">
                          {["PNG", "JPG", "JPEG", "WEBP"].map((fmt) => (
                            <span key={fmt} className="px-2 py-0.5 bg-gray-100 rounded-md font-medium">{fmt}</span>
                          ))}
                          <span className="text-gray-300">|</span>
                          <span>Max 10 MB</span>
                        </div>

                        {/* CTA Button */}
                        {!isDragActive && (
                          <button className="mt-2 inline-flex items-center gap-2.5 px-8 py-3.5 text-sm font-semibold text-white rounded-xl transition-all duration-200 active:scale-[0.97]" style={{
                            background: 'linear-gradient(135deg, #22c55e 0%, #16a34a 50%, #15803d 100%)',
                            boxShadow: '0 1px 2px rgba(0,0,0,0.05), 0 4px 16px rgba(34, 197, 94, 0.3), inset 0 1px 0 rgba(255,255,255,0.15)',
                          }}
                          onMouseEnter={e => {
                            e.currentTarget.style.boxShadow = '0 2px 4px rgba(0,0,0,0.06), 0 8px 28px rgba(34, 197, 94, 0.4), inset 0 1px 0 rgba(255,255,255,0.2)';
                            e.currentTarget.style.transform = 'translateY(-1px)';
                          }}
                          onMouseLeave={e => {
                            e.currentTarget.style.boxShadow = '0 1px 2px rgba(0,0,0,0.05), 0 4px 16px rgba(34, 197, 94, 0.3), inset 0 1px 0 rgba(255,255,255,0.15)';
                            e.currentTarget.style.transform = 'translateY(0)';
                          }}
                          >
                            <ImagePlus className="h-4 w-4" />
                            Choose Image
                            <ArrowRight className="h-4 w-4 ml-0.5" />
                          </button>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                /* ─ Preview while analyzing ─ */
                <div className="max-w-4xl mx-auto">
                  <div className="card-elevated overflow-hidden rounded-2xl">
                    <div className="grid grid-cols-1 md:grid-cols-2">
                      {/* image */}
                      <div className="relative bg-gray-950 flex items-center justify-center min-h-[320px]">
                        <img
                          src={previewUrl}
                          alt="Uploaded leaf"
                          className="max-h-80 w-full object-contain p-6"
                        />
                        {showAnalyzing && (
                          <div className="absolute inset-0 bg-black/60 backdrop-blur-[2px] flex flex-col items-center justify-center gap-4">
                            {/* Premium spinner */}
                            <div className="relative">
                              <div className="w-16 h-16 rounded-full border-[3px] border-white/10" />
                              <div className="absolute inset-0 w-16 h-16 rounded-full border-[3px] border-transparent border-t-emerald-400 animate-spin" />
                              <div className="absolute inset-0 flex items-center justify-center">
                                <Leaf className="h-6 w-6 text-emerald-400" />
                              </div>
                            </div>
                            <p className="text-white/90 font-semibold text-base">Analyzing leaf...</p>
                          </div>
                        )}
                      </div>
                      {/* info */}
                      <div className="p-8 flex flex-col justify-center gap-6 bg-white">
                        <div>
                          <p className="section-label">Uploaded File</p>
                          <p className="text-gray-900 font-bold text-lg break-all mt-1">{fileName}</p>
                        </div>
                        {showAnalyzing ? (
                          <div className="space-y-5">
                            <div className="flex items-center gap-2.5">
                              <span className="relative flex h-2.5 w-2.5">
                                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                                <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-emerald-500"></span>
                              </span>
                              <span className="text-emerald-700 font-semibold text-sm">AI analysis in progress</span>
                            </div>

                            {/* Steps */}
                            <div className="space-y-3">
                              {STEPS.map(({ num, label, icon: StepIcon }, i) => (
                                <div key={num} className="flex items-center gap-3 animate-fade-in-up" style={{ animationDelay: `${i * 150}ms` }}>
                                  <div className="w-8 h-8 rounded-lg bg-emerald-50 flex items-center justify-center shrink-0">
                                    <StepIcon className="h-4 w-4 text-emerald-600" />
                                  </div>
                                  <div className="flex-1">
                                    <p className="text-sm text-gray-700 font-medium">{label}</p>
                                  </div>
                                  <div className="w-4 h-4 rounded-full border-2 border-emerald-200 animate-pulse-soft" />
                                </div>
                              ))}
                            </div>

                            {/* Shimmer progress bar */}
                            <div className="h-1.5 bg-gray-100 rounded-full overflow-hidden">
                              <div className="h-full w-2/3 bg-gradient-to-r from-emerald-400 via-green-300 to-emerald-400 rounded-full animate-shimmer" style={{ backgroundSize: '200% 100%' }} />
                            </div>
                          </div>
                        ) : mutation.isError ? (
                          <div className="space-y-4">
                            <p className="text-red-600 font-semibold flex items-center gap-2">
                              <XCircle className="h-5 w-5" />
                              {showNotPlantPopup
                                ? "This doesn't look like a plant leaf"
                                : "Analysis failed"}
                            </p>
                            <p className="text-gray-500 text-sm">
                              {showNotPlantPopup
                                ? "Please upload a close-up photo of a real plant leaf."
                                : (mutation.error as any)?.message || "An unexpected error occurred."}
                            </p>
                            <button onClick={handleReset} className="btn-ghost px-4 py-2.5 text-sm">
                              <RefreshCw className="h-4 w-4" /> Try another image
                            </button>
                          </div>
                        ) : null}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ── Error banner ─────────────────────────── */}
          {mutation.isError && !showNotPlantPopup && !previewUrl && (
            <div className="max-w-3xl mx-auto mb-10 rounded-2xl border border-red-100 bg-red-50/80 backdrop-blur-sm p-5 flex items-start gap-4 animate-fade-in-up">
              <div className="bg-red-100 rounded-xl p-2.5 shrink-0">
                <AlertCircle className="h-5 w-5 text-red-500" />
              </div>
              <div>
                <h3 className="font-bold text-red-900 text-sm">Analysis Failed</h3>
                <p className="text-red-700 text-sm mt-0.5">
                  {(mutation.error as any)?.message || "An error occurred while analysing the image."}
                </p>
              </div>
            </div>
          )}

          {/* ══════════════════════════════════════════════
              RESULTS
              ══════════════════════════════════════════════ */}
          {showResults && (
            <div className="fade-in space-y-8">
              {/* Status bar */}
              {isScene ? (
                <div className="rounded-2xl bg-orange-50/80 backdrop-blur-sm border border-orange-200/50 p-5 flex items-center justify-between gap-4">
                  <div className="flex items-center gap-3">
                    <div className="bg-orange-100 rounded-xl p-2.5 shrink-0">
                      <AlertCircle className="h-5 w-5 text-orange-500" />
                    </div>
                    <div>
                      <p className="font-bold text-orange-900 text-sm">Wide / Garden Photo — Result may be inaccurate</p>
                      <p className="text-orange-700/80 text-sm mt-0.5">For best results, upload a close-up photo of a single leaf.</p>
                    </div>
                  </div>
                  <button onClick={handleReset} className="btn-ghost px-4 py-2.5 text-sm shrink-0">
                    <RefreshCw className="h-4 w-4" /> New Scan
                  </button>
                </div>
              ) : isUnsupported ? (
                <div className="rounded-2xl bg-amber-50/80 backdrop-blur-sm border border-amber-200/50 p-5 flex items-center justify-between gap-4">
                  <div className="flex items-center gap-3">
                    <div className="bg-amber-100 rounded-xl p-2.5 shrink-0">
                      <AlertCircle className="h-5 w-5 text-amber-500" />
                    </div>
                    <div>
                      <p className="font-bold text-amber-900 text-sm">
                        {unsupportedInfo?.isOutdoor ? "Outdoor Photo — Result may be unreliable" : "Plant outside training dataset — Best guess shown"}
                      </p>
                      <p className="text-amber-700/80 text-sm mt-0.5">{unsupportedInfo?.message}</p>
                    </div>
                  </div>
                  <button onClick={handleReset} className="btn-ghost px-4 py-2.5 text-sm shrink-0">
                    <RefreshCw className="h-4 w-4" /> New Scan
                  </button>
                </div>
              ) : (
                <div className="rounded-2xl bg-emerald-50/80 backdrop-blur-sm border border-emerald-200/50 p-5 flex items-center justify-between gap-4">
                  <div className="flex items-center gap-3">
                    <div className="bg-emerald-100 rounded-xl p-2.5 shrink-0">
                      <CheckCircle className="h-5 w-5 text-emerald-500" />
                    </div>
                    <div>
                      <p className="font-bold text-emerald-900 text-sm">Analysis Complete</p>
                      <p className="text-emerald-700/80 text-sm mt-0.5">Disease detection finished successfully.</p>
                    </div>
                  </div>
                  <button onClick={handleReset} className="btn-ghost px-4 py-2.5 text-sm shrink-0">
                    <RefreshCw className="h-4 w-4" /> New Scan
                  </button>
                </div>
              )}

              {/* Two-column layout */}
              <div className="grid grid-cols-1 lg:grid-cols-5 gap-8 items-start">
                {/* Uploaded image — left sticky panel */}
                <div className="lg:col-span-2">
                  <div className="card-elevated overflow-hidden sticky top-20 rounded-2xl">
                    <div className="bg-gray-950 flex items-center justify-center min-h-[280px] relative">
                      {previewUrl && (
                        <img
                          src={previewUrl}
                          alt="Analyzed leaf"
                          className="max-h-72 w-full object-contain p-6"
                        />
                      )}
                      {/* Overlay badge */}
                      <div className="absolute top-4 left-4">
                        <div className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold backdrop-blur-sm ${
                          prediction?.disease === "None" || prediction?.disease?.toLowerCase().includes("healthy")
                            ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-400/30"
                            : "bg-red-500/20 text-red-300 ring-1 ring-red-400/30"
                        }`}>
                          <Leaf className="h-3 w-3" />
                          {prediction?.disease === "None"
                            ? `Healthy`
                            : prediction?.disease || "Detected"}
                        </div>
                      </div>
                    </div>
                    <div className="p-5 border-t border-gray-100 bg-white">
                      <p className="section-label">Uploaded Image</p>
                      <p className="text-gray-700 text-sm font-medium mt-1 truncate">{fileName}</p>
                      <div className="mt-3 flex items-center gap-2">
                        <div className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold ${
                          prediction?.disease === "None" || prediction?.disease?.toLowerCase().includes("healthy")
                            ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200/50"
                            : "bg-red-50 text-red-700 ring-1 ring-red-200/50"
                        }`}>
                          <Leaf className="h-3.5 w-3.5" />
                          {prediction?.plant || "Unknown"}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Prediction details — right */}
                <div className="lg:col-span-3">
                  <PredictionCard prediction={prediction} isUnsupported={isUnsupported} />
                </div>
              </div>
            </div>
          )}

          {/* ══════════════════════════════════════════════
              FEATURE CARDS (idle state)
              ══════════════════════════════════════════════ */}
          {!previewUrl && !showResults && !showAnalyzing && (
            <>
              {/* Section header */}
              <div className="text-center mb-10 mt-4">
                <p className="section-label text-emerald-600">How it works</p>
                <h2 className="text-2xl sm:text-3xl font-extrabold text-gray-900 mt-2 tracking-tight">
                  Three steps to a healthier crop
                </h2>
                <p className="text-gray-500 text-base mt-3 max-w-lg mx-auto">
                  Our AI pipeline analyzes your plant photo in seconds and delivers actionable insights.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                {[
                  {
                    icon: Upload,
                    gradient: "from-emerald-500 to-green-600",
                    glow: "emerald",
                    step: "01",
                    title: "Upload Photo",
                    desc: "Drag & drop or tap to upload any plant leaf photo. Works on desktop and mobile.",
                  },
                  {
                    icon: Microscope,
                    gradient: "from-blue-500 to-indigo-600",
                    glow: "blue",
                    step: "02",
                    title: "AI Analysis",
                    desc: "MobileNetV2 deep learning model trained on 30,000+ images delivers sub-second diagnosis.",
                  },
                  {
                    icon: FlaskConical,
                    gradient: "from-violet-500 to-purple-600",
                    glow: "violet",
                    step: "03",
                    title: "Get Treatment",
                    desc: "Receive expert chemical, cultural & preventive treatment plans tailored to the disease.",
                  },
                ].map(({ icon: Icon, gradient, glow, step, title, desc }, index) => (
                  <div
                    key={title}
                    className={`group relative overflow-hidden rounded-2xl bg-white border border-gray-100 p-7 transition-all duration-300 hover:-translate-y-1 hover:shadow-card-hover animate-fade-in-up`}
                    style={{ animationDelay: `${index * 100}ms` }}
                  >
                    {/* Step number */}
                    <span className="absolute top-5 right-5 text-[64px] font-extrabold text-gray-50 leading-none select-none transition-colors duration-300 group-hover:text-gray-100/80">
                      {step}
                    </span>

                    {/* Icon */}
                    <div className="relative mb-5">
                      <div className={`absolute -inset-2 bg-gradient-to-br ${gradient} opacity-0 group-hover:opacity-10 rounded-2xl blur-xl transition-opacity duration-500`} />
                      <div className={`relative w-12 h-12 rounded-xl bg-gradient-to-br ${gradient} flex items-center justify-center shadow-lg shadow-${glow}-500/20`}>
                        <Icon className="h-5 w-5 text-white" />
                      </div>
                    </div>

                    {/* Content */}
                    <h3 className="font-bold text-gray-900 text-base mb-2 relative">{title}</h3>
                    <p className="text-gray-500 text-sm leading-relaxed relative">{desc}</p>

                    {/* Bottom accent line */}
                    <div className={`absolute bottom-0 left-0 right-0 h-[2px] bg-gradient-to-r ${gradient} opacity-0 group-hover:opacity-100 transition-opacity duration-300`} />
                  </div>
                ))}
              </div>

              {/* ── Trust badges ──────────────────────────── */}
              <div className="mt-16 flex flex-wrap justify-center gap-x-10 gap-y-4 items-center">
                {[
                  { icon: Shield, text: "Secure & Private" },
                  { icon: Zap, text: "Sub-second Speed" },
                  { icon: Clock, text: "Always Available" },
                  { icon: Sparkles, text: "Free to Use" },
                ].map(({ icon: TrustIcon, text }) => (
                  <div key={text} className="flex items-center gap-2 text-gray-400 text-sm">
                    <TrustIcon className="h-4 w-4" />
                    <span>{text}</span>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </div>

      {/* ══════════════════════════════════════════════════
          POPUPS (preserved but polished)
          ══════════════════════════════════════════════════ */}

      {/* Not a Plant */}
      {showNotPlantPopup && (
        <div className="fixed inset-0 bg-black/50 backdrop-blur-md flex items-center justify-center z-50 p-4" onClick={() => setShowNotPlantPopup(false)}>
          <div className="pop-in bg-white rounded-2xl p-8 max-w-md w-full relative shadow-elevated" onClick={e => e.stopPropagation()}>
            <button
              onClick={() => setShowNotPlantPopup(false)}
              className="absolute top-4 right-4 text-gray-300 hover:text-gray-600 transition-colors"
            >
              <XCircle className="h-5 w-5" />
            </button>
            <div className="flex flex-col items-center text-center gap-5">
              <div className="w-16 h-16 rounded-2xl bg-amber-50 flex items-center justify-center">
                <AlertCircle className="h-8 w-8 text-amber-500" />
              </div>
              <div>
                <h3 className="text-xl font-extrabold text-gray-900">Not a Plant Image</h3>
                <p className="text-gray-500 text-sm mt-1">Please upload a real leaf or plant photo.</p>
              </div>
              <div className="w-full bg-gray-50/80 rounded-xl p-4 text-left space-y-2 text-sm border border-gray-100">
                <p className="font-semibold text-gray-700 mb-2 text-xs uppercase tracking-wider">We reject:</p>
                {["Shirts / clothing with leaf prints", "Paintings, posters, screen screenshots", "Insects, animals, or random objects", "Food, people, or vehicles"].map((item) => (
                  <div key={item} className="flex items-center gap-2 text-red-600 text-sm">
                    <XCircle className="h-3.5 w-3.5 shrink-0" /><span>{item}</span>
                  </div>
                ))}
                <p className="font-semibold text-gray-700 mt-4 mb-2 text-xs uppercase tracking-wider">We accept:</p>
                {["Real plant leaf — outdoor or lab photo", "Close-up of a diseased or healthy leaf"].map((item) => (
                  <div key={item} className="flex items-center gap-2 text-emerald-600 text-sm">
                    <CheckCircle className="h-3.5 w-3.5 shrink-0" /><span>{item}</span>
                  </div>
                ))}
              </div>
              <button
                onClick={() => { setShowNotPlantPopup(false); handleReset(); }}
                className="btn-primary w-full py-3"
              >
                Try Again
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Unsupported Plant / Out-of-Distribution Leaf */}
      {showUnsupportedPopup && (
        <div className="fixed inset-0 bg-black/50 backdrop-blur-md flex items-center justify-center z-50 p-4" onClick={() => setShowUnsupportedPopup(false)}>
          <div className="pop-in bg-white rounded-2xl p-8 max-w-md w-full relative shadow-elevated" onClick={e => e.stopPropagation()}>
            <button
              onClick={() => setShowUnsupportedPopup(false)}
              className="absolute top-4 right-4 text-gray-300 hover:text-gray-600 transition-colors"
            >
              <XCircle className="h-5 w-5" />
            </button>
            <div className="flex flex-col items-center text-center gap-5">
              <div className={`w-16 h-16 rounded-2xl flex items-center justify-center ${unsupportedInfo?.isOod ? "bg-red-50" : "bg-amber-50"}`}>
                <AlertCircle className={`h-8 w-8 ${unsupportedInfo?.isOod ? "text-red-500" : "text-amber-500"}`} />
              </div>
              <div>
                <h3 className="text-xl font-extrabold text-gray-900">
                  {unsupportedInfo?.isOod
                    ? "Unsupported Plant Detected"
                    : unsupportedInfo?.isOutdoor
                    ? "Outdoor Photo Detected"
                    : "Plant May Not Be In Dataset"}
                </h3>
                <p className="text-gray-500 text-sm mt-2 leading-relaxed">
                  {unsupportedInfo?.isOod
                    ? "This leaf does not appear to belong to any of the plants our AI was trained on. The result cannot be trusted."
                    : unsupportedInfo?.message || "Our model could not confidently identify this plant."}
                </p>
              </div>

              {/* Warning notice for OOD */}
              {unsupportedInfo?.isOod && (
                <div className="w-full bg-red-50/80 rounded-xl p-4 text-left text-sm border border-red-200/50 space-y-2">
                  <p className="font-semibold text-red-800 text-xs uppercase tracking-wider">Why is this happening?</p>
                  <p className="text-red-700 text-sm leading-relaxed">
                    Our AI is trained exclusively on 5 plant types and 25 leaf conditions. When it encounters a leaf from a different plant
                    (e.g. mango, banana, rose, neem), the model's uncertainty is very high. We detect this automatically and warn you instead
                    of showing a misleading result.
                  </p>
                </div>
              )}

              {unsupportedInfo && !unsupportedInfo.isOod && !unsupportedInfo.isOutdoor && (
                <div className="w-full bg-gray-50/80 rounded-xl p-4 text-sm border border-gray-100 space-y-3">
                  <div className="flex justify-between items-center">
                    <span className="text-gray-500">Confidence</span>
                    <span className="font-bold text-amber-600">{unsupportedInfo.score}%</span>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-gray-500">Best Guess</span>
                    <span className="font-bold text-gray-700">{unsupportedInfo.bestGuess}</span>
                  </div>
                </div>
              )}
              <div className="w-full bg-gray-50/80 rounded-xl p-4 text-left border border-gray-100">
                <p className="section-label mb-3">Supported Plants Only</p>
                <div className="flex flex-wrap gap-2">
                  {PLANTS.map(({ name, emoji }) => (
                    <span key={name} className="inline-flex items-center gap-1.5 bg-white border border-gray-200 text-gray-700 text-sm px-3 py-1.5 rounded-lg shadow-sm">{emoji} {name}</span>
                  ))}
                </div>
              </div>
              <div className="w-full flex gap-3">
                <button
                  onClick={() => { setShowUnsupportedPopup(false); handleReset(); }}
                  className="flex-1 py-3 rounded-xl font-semibold text-sm border border-gray-200 text-gray-700 hover:bg-gray-50 transition-colors"
                >
                  Upload Different Photo
                </button>
                {!unsupportedInfo?.isOod && (
                  <button
                    onClick={() => setShowUnsupportedPopup(false)}
                    className="flex-1 btn-primary py-3 text-sm"
                  >
                    View Best Guess <ChevronRight className="h-4 w-4" />
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Scene / Garden Photo Warning */}
      {showScenePopup && (
        <div className="fixed inset-0 bg-black/50 backdrop-blur-md flex items-center justify-center z-50 p-4" onClick={() => setShowScenePopup(false)}>
          <div className="pop-in bg-white rounded-2xl p-8 max-w-md w-full relative shadow-elevated" onClick={e => e.stopPropagation()}>
            <button
              onClick={() => setShowScenePopup(false)}
              className="absolute top-4 right-4 text-gray-300 hover:text-gray-600 transition-colors"
            >
              <XCircle className="h-5 w-5" />
            </button>
            <div className="flex flex-col items-center text-center gap-5">
              <div className="w-16 h-16 rounded-2xl bg-orange-50 flex items-center justify-center">
                <AlertCircle className="h-8 w-8 text-orange-500" />
              </div>
              <div>
                <h3 className="text-xl font-extrabold text-gray-900">Wide Photo Detected</h3>
                <p className="text-gray-500 text-sm mt-2 leading-relaxed">
                  {sceneMessage || "This looks like a garden or field photo. Our AI works best with close-up leaf photos."}
                </p>
              </div>
              <div className="w-full bg-gray-50/80 rounded-xl p-4 text-left space-y-3 text-sm border border-gray-100">
                <p className="font-semibold text-gray-700 text-xs uppercase tracking-wider">For accurate results:</p>
                {[
                  "Take a close-up photo of a single leaf",
                  "Make sure the leaf fills most of the frame",
                  "Include visible symptoms (spots, discoloration, etc.)",
                  "Avoid full plant, garden, or landscape photos",
                ].map((tip) => (
                  <div key={tip} className="flex items-start gap-2 text-emerald-700 text-sm">
                    <CheckCircle className="h-3.5 w-3.5 shrink-0 mt-0.5" /><span>{tip}</span>
                  </div>
                ))}
              </div>
              <div className="w-full bg-gray-50/80 rounded-xl p-4 text-left border border-gray-100">
                <p className="section-label mb-3">Supported Plants</p>
                <div className="flex flex-wrap gap-2">
                  {PLANTS.map(({ name, emoji }) => (
                    <span key={name} className="inline-flex items-center gap-1.5 bg-white border border-gray-200 text-gray-700 text-sm px-3 py-1.5 rounded-lg shadow-sm">{emoji} {name}</span>
                  ))}
                </div>
              </div>
              <div className="w-full flex gap-3">
                <button
                  onClick={() => { setShowScenePopup(false); handleReset(); }}
                  className="flex-1 py-3 rounded-xl font-semibold text-sm border border-gray-200 text-gray-700 hover:bg-gray-50 transition-colors"
                >
                  Upload New Photo
                </button>
                <button
                  onClick={() => setShowScenePopup(false)}
                  className="flex-1 btn-primary py-3 text-sm"
                >
                  View Result Anyway
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
