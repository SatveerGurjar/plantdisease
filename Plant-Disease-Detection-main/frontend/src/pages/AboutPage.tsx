import { Leaf, Zap, Brain, ShieldCheck, Sprout, FlaskConical, BarChart3, ArrowRight, Layers, Code2, Database, Cpu } from "lucide-react";
import { Link } from "react-router-dom";

const STATS = [
  { value: "25+", label: "Disease Classes", icon: Layers },
  { value: "30K+", label: "Training Images", icon: Database },
  { value: "80%+", label: "Validation Accuracy", icon: BarChart3 },
  { value: "<2s",  label: "Inference Time", icon: Zap },
];

const FEATURES = [
  {
    icon: Brain,
    title: "MobileNetV2 Transfer Learning",
    desc: "Pre-trained on ImageNet, fine-tuned on PlantVillage + PlantDoc combined dataset for robust real-world performance.",
    gradient: "from-violet-500 to-purple-600",
  },
  {
    icon: Zap,
    title: "Real-time Detection",
    desc: "Sub-second inference using optimised TensorFlow model. Get disease diagnosis and confidence scores instantly.",
    gradient: "from-amber-500 to-orange-600",
  },
  {
    icon: FlaskConical,
    title: "Treatment Recommendations",
    desc: "Detailed chemical, cultural, and preventive treatment plans for every detected disease — powered by expert-curated data.",
    gradient: "from-blue-500 to-indigo-600",
  },
  {
    icon: ShieldCheck,
    title: "Strong Image Validation",
    desc: "8-layer validation pipeline rejects shirts with leaf prints, insects, posters, and non-plant photos before analysis.",
    gradient: "from-emerald-500 to-green-600",
  },
  {
    icon: Sprout,
    title: "Real-world Photo Support",
    desc: "Trained on both lab PlantVillage images and outdoor PlantDoc field photos — works on your phone camera shots.",
    gradient: "from-teal-500 to-cyan-600",
  },
  {
    icon: BarChart3,
    title: "Confidence Scoring",
    desc: "Every prediction comes with a confidence percentage and severity level — low, medium, or high — so you can prioritise action.",
    gradient: "from-rose-500 to-pink-600",
  },
];

const DISEASES: { plant: string; emoji: string; diseases: string[] }[] = [
  { plant: "Apple",  emoji: "🍎", diseases: ["Apple Scab","Black Rot","Cedar Apple Rust","Healthy"] },
  { plant: "Corn",   emoji: "🌽", diseases: ["Cercospora Leaf Spot","Common Rust","Northern Leaf Blight","Healthy"] },
  { plant: "Grape",  emoji: "🍇", diseases: ["Black Rot","Esca (Black Measles)","Leaf Blight","Healthy"] },
  { plant: "Potato", emoji: "🥔", diseases: ["Early Blight","Late Blight","Healthy"] },
  { plant: "Tomato", emoji: "🍅", diseases: ["Bacterial Spot","Early Blight","Late Blight","Leaf Mold","Septoria Leaf Spot","Spider Mites","Target Spot","Yellow Leaf Curl Virus","Mosaic Virus","Healthy"] },
];

const STACK = [
  { label: "Frontend", icon: Code2, items: ["React 18","TypeScript","Tailwind CSS","Vite"] },
  { label: "Backend",  icon: Cpu,   items: ["Python 3.11","FastAPI","Uvicorn","Pydantic"] },
  { label: "AI / ML",  icon: Brain, items: ["TensorFlow / Keras","MobileNetV2","NumPy","Pillow"] },
  { label: "Data",     icon: Database, items: ["PlantVillage","PlantDoc","31 K+ images","25 classes"] },
];

const TEAM = [
  { name: "Satveer Gurjar",  role: "Full-Stack & Backend & API & Frontend & Testing", initials: "SG" },
  { name: "Satvik",         role: "ML Lead", initials: "SA" },
  { name: "Vikas",          role: "UX", initials: "VI" },
];

export function AboutPage() {
  return (
    <div>

      {/* ══════════════════════════════════════════════════
          HERO — Dark premium
          ══════════════════════════════════════════════════ */}
      <section className="relative overflow-hidden bg-gray-950">
        <div className="absolute inset-0">
          <div className="absolute inset-0 bg-[radial-gradient(ellipse_80%_50%_at_50%_-20%,rgba(34,197,94,0.1),transparent_70%)]" />
          <div className="absolute inset-0 bg-[radial-gradient(ellipse_50%_80%_at_0%_50%,rgba(59,130,246,0.06),transparent_60%)]" />
          <div className="absolute bottom-0 left-0 right-0 h-px bg-gradient-to-r from-transparent via-emerald-500/20 to-transparent" />
          <div className="absolute inset-0 opacity-[0.03]" style={{
            backgroundSize: '60px 60px',
            backgroundImage: 'linear-gradient(to right, white 1px, transparent 1px), linear-gradient(to bottom, white 1px, transparent 1px)',
          }} />
        </div>

        <div className="relative container py-24 sm:py-32">
          <div className="max-w-3xl mx-auto text-center space-y-7">
            <span className="animate-fade-in-up inline-flex items-center gap-2 bg-white/[0.06] border border-white/[0.08] text-emerald-400 text-xs font-medium tracking-wider uppercase px-4 py-2 rounded-full">
              <Leaf className="h-3.5 w-3.5" /> Open Source Project
            </span>
            <h1 className="animate-fade-in-up-delay text-4xl sm:text-5xl lg:text-6xl font-extrabold text-white leading-[1.1] tracking-tight">
              About{" "}
              <span className="bg-gradient-to-r from-emerald-400 via-green-300 to-teal-400 bg-clip-text text-transparent">
                PlantCare AI
              </span>
            </h1>
            <p className="animate-fade-in-up-delay-2 text-gray-400 text-base sm:text-lg leading-relaxed max-w-2xl mx-auto">
              An AI-powered plant disease detection system built to help farmers, gardeners, and agricultural professionals
              identify and treat crop diseases — fast and accurately.
            </p>
            <div className="animate-fade-in-up-delay-3">
              <Link to="/" className="inline-flex items-center gap-2.5 bg-white text-gray-900 font-semibold px-7 py-3 rounded-xl shadow-lg hover:shadow-xl hover:-translate-y-0.5 transition-all duration-200">
                <Zap className="h-4 w-4 text-emerald-600" /> Try the Detector <ArrowRight className="h-4 w-4 text-gray-400" />
              </Link>
            </div>
          </div>
        </div>

        <div className="absolute bottom-0 left-0 right-0 h-24 bg-gradient-to-t from-[#fafafa] to-transparent" />
      </section>

      {/* ── Stats ────────────────────────────────────── */}
      <section className="relative -mt-10 z-10">
        <div className="container">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 max-w-4xl mx-auto">
            {STATS.map(({ value, label, icon: Icon }) => (
              <div key={label} className="bg-white rounded-2xl border border-gray-100 p-6 text-center transition-all duration-300 hover:-translate-y-1" style={{
                boxShadow: '0 1px 3px rgba(0,0,0,0.02), 0 8px 24px rgba(0,0,0,0.04)',
              }}>
                <div className="w-10 h-10 rounded-xl bg-emerald-50 flex items-center justify-center mx-auto mb-3">
                  <Icon className="h-5 w-5 text-emerald-600" />
                </div>
                <p className="text-2xl sm:text-3xl font-extrabold text-gray-900 tracking-tight">{value}</p>
                <p className="text-xs text-gray-500 font-medium mt-1">{label}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <div className="container py-20 space-y-24">

        {/* ── Mission ─────────────────────────────────── */}
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-16 items-center">
          <div className="space-y-6">
            <p className="text-xs font-semibold uppercase tracking-wider text-emerald-600">Our Mission</p>
            <h2 className="text-3xl sm:text-4xl font-extrabold text-gray-900 leading-tight tracking-tight">
              Democratising{" "}
              <span className="gradient-text">Agricultural AI</span>
            </h2>
            <p className="text-gray-600 text-lg leading-relaxed">
              Crop diseases cost farmers billions every year. We built PlantCare AI to put
              expert-level disease diagnosis in every farmer's pocket — for free. By combining
              deep learning with curated treatment data, we help protect yields and promote
              sustainable farming worldwide.
            </p>
            <p className="text-gray-500 leading-relaxed">
              Upload a photo. Get a diagnosis in under 2 seconds. Know exactly what to do next.
            </p>
          </div>
          <div className="grid grid-cols-2 gap-4">
            {[
              { text: "31K+ training images", gradient: "from-emerald-500 to-green-600" },
              { text: "PlantVillage + PlantDoc", gradient: "from-blue-500 to-indigo-600" },
              { text: "5 crop families", gradient: "from-amber-500 to-orange-600" },
              { text: "25 disease classes", gradient: "from-violet-500 to-purple-600" },
            ].map(({ text, gradient }) => (
              <div key={text} className="group bg-white rounded-2xl border border-gray-100 p-5 flex items-start gap-3 transition-all duration-300 hover:-translate-y-0.5 hover:shadow-card-hover">
                <div className={`w-9 h-9 rounded-xl bg-gradient-to-br ${gradient} flex items-center justify-center shrink-0 shadow-sm`}>
                  <ShieldCheck className="h-4 w-4 text-white" />
                </div>
                <p className="text-sm font-semibold text-gray-800 mt-1">{text}</p>
              </div>
            ))}
          </div>
        </section>

        {/* ── Features ────────────────────────────────── */}
        <section>
          <div className="text-center mb-12">
            <p className="text-xs font-semibold uppercase tracking-wider text-emerald-600 mb-2">What We Built</p>
            <h2 className="text-3xl sm:text-4xl font-extrabold text-gray-900 tracking-tight">Key Features</h2>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {FEATURES.map(({ icon: Icon, title, desc, gradient }, index) => (
              <div key={title} className="group relative bg-white rounded-2xl border border-gray-100 p-7 transition-all duration-300 hover:-translate-y-1 overflow-hidden animate-fade-in-up" style={{
                boxShadow: '0 1px 3px rgba(0,0,0,0.02), 0 4px 12px rgba(0,0,0,0.03)',
                animationDelay: `${index * 80}ms`,
              }}>
                <div className="relative mb-5">
                  <div className={`absolute -inset-2 bg-gradient-to-br ${gradient} opacity-0 group-hover:opacity-10 rounded-2xl blur-xl transition-opacity duration-500`} />
                  <div className={`relative w-11 h-11 rounded-xl bg-gradient-to-br ${gradient} flex items-center justify-center shadow-md`}>
                    <Icon className="h-5 w-5 text-white" />
                  </div>
                </div>
                <h3 className="font-bold text-gray-900 mb-2 text-base relative">{title}</h3>
                <p className="text-sm text-gray-500 leading-relaxed relative">{desc}</p>
                <div className={`absolute bottom-0 left-0 right-0 h-[2px] bg-gradient-to-r ${gradient} opacity-0 group-hover:opacity-100 transition-opacity duration-300`} />
              </div>
            ))}
          </div>
        </section>

        {/* ── Supported Diseases ──────────────────────── */}
        <section>
          <div className="text-center mb-12">
            <p className="text-xs font-semibold uppercase tracking-wider text-emerald-600 mb-2">Disease Coverage</p>
            <h2 className="text-3xl sm:text-4xl font-extrabold text-gray-900 tracking-tight">Supported Plant Diseases</h2>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {DISEASES.map(({ plant, emoji, diseases }) => (
              <div key={plant} className="group bg-white rounded-2xl border border-gray-100 overflow-hidden transition-all duration-300 hover:-translate-y-1" style={{
                boxShadow: '0 1px 3px rgba(0,0,0,0.02), 0 4px 12px rgba(0,0,0,0.03)',
              }}>
                <div className="bg-gray-950 px-5 py-4 flex items-center gap-3">
                  <span className="text-2xl">{emoji}</span>
                  <span className="font-bold text-white text-base">{plant}</span>
                  <span className="ml-auto bg-white/10 text-gray-300 text-xs font-semibold px-2.5 py-1 rounded-full ring-1 ring-white/10">{diseases.length} classes</span>
                </div>
                <ul className="px-5 py-5 space-y-2.5">
                  {diseases.map(d => (
                    <li key={d} className={`text-sm flex items-center gap-2.5 ${d === 'Healthy' ? 'text-emerald-600 font-semibold' : 'text-gray-600'}`}>
                      <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${d === 'Healthy' ? 'bg-emerald-400' : 'bg-gray-300'}`} />
                      {d}
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </section>

        {/* ── Tech Stack ──────────────────────────────── */}
        <section className="relative overflow-hidden bg-gray-950 rounded-3xl p-8 sm:p-12">
          <div className="absolute inset-0 bg-[radial-gradient(ellipse_80%_50%_at_50%_0%,rgba(34,197,94,0.08),transparent_60%)]" />
          <div className="absolute inset-0 opacity-[0.03]" style={{
            backgroundSize: '40px 40px',
            backgroundImage: 'linear-gradient(to right, white 1px, transparent 1px), linear-gradient(to bottom, white 1px, transparent 1px)',
          }} />

          <div className="relative text-center mb-10">
            <p className="text-xs font-semibold uppercase tracking-wider text-gray-500 mb-2">Under the Hood</p>
            <h2 className="text-3xl font-extrabold text-white tracking-tight">Technology Stack</h2>
          </div>
          <div className="relative grid grid-cols-2 md:grid-cols-4 gap-4">
            {STACK.map(({ label, icon: Icon, items }) => (
              <div key={label} className="bg-white/[0.05] border border-white/[0.08] rounded-2xl p-5 backdrop-blur-sm hover:bg-white/[0.08] transition-all duration-300">
                <div className="flex items-center gap-2 mb-4">
                  <div className="w-7 h-7 rounded-lg bg-emerald-500/10 flex items-center justify-center">
                    <Icon className="h-3.5 w-3.5 text-emerald-400" />
                  </div>
                  <p className="text-xs font-semibold uppercase tracking-wider text-emerald-400">{label}</p>
                </div>
                <ul className="space-y-2.5">
                  {items.map(item => (
                    <li key={item} className="text-sm text-gray-400 flex items-center gap-2.5">
                      <span className="w-1 h-1 bg-emerald-500/60 rounded-full" />{item}
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </section>

        {/* ── Team ────────────────────────────────────── */}
        <section>
          <div className="text-center mb-12">
            <p className="text-xs font-semibold uppercase tracking-wider text-emerald-600 mb-2">The Team</p>
            <h2 className="text-3xl sm:text-4xl font-extrabold text-gray-900 tracking-tight">Built By</h2>
          </div>
          <div className="flex flex-wrap justify-center gap-6">
            {TEAM.map(({ name, role, initials }) => (
              <div key={name} className="group bg-white rounded-2xl border border-gray-100 p-8 text-center w-60 transition-all duration-300 hover:-translate-y-1" style={{
                boxShadow: '0 1px 3px rgba(0,0,0,0.02), 0 4px 12px rgba(0,0,0,0.03)',
              }}>
                <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-emerald-400 to-green-600 flex items-center justify-center text-white text-xl font-extrabold mx-auto mb-4 shadow-lg shadow-emerald-500/15 group-hover:shadow-emerald-500/25 transition-shadow duration-300">
                  {initials}
                </div>
                <p className="font-bold text-gray-900">{name}</p>
                <p className="text-sm text-gray-500 mt-1">{role}</p>
              </div>
            ))}
          </div>
        </section>

        {/* ── Disclaimer ──────────────────────────────── */}
        <section className="rounded-2xl bg-amber-50/60 border border-amber-200/50 p-7">
          <div className="flex items-start gap-4">
            <div className="w-10 h-10 rounded-xl bg-amber-100 flex items-center justify-center shrink-0">
              <ShieldCheck className="h-5 w-5 text-amber-600" />
            </div>
            <div>
              <h3 className="font-bold text-amber-900 mb-2">Important Disclaimer</h3>
              <p className="text-amber-800/80 text-sm leading-relaxed">
                PlantCare AI provides disease detection suggestions based on image analysis. Results should be used
                as a preliminary assessment only. For critical agricultural or commercial decisions, consult qualified
                agronomists or plant pathologists. Prediction accuracy varies with image quality, lighting, and disease stage.
              </p>
            </div>
          </div>
        </section>

      </div>
    </div>
  );
}
