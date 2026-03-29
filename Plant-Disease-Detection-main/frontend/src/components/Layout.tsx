import React, { useState, useEffect } from "react";
import { Link, useLocation } from "react-router-dom";
import { Leaf, Scan, Info, ArrowRight, Sparkles, Menu, X } from "lucide-react";

interface LayoutProps {
  children: React.ReactNode;
}

export function Layout({ children }: LayoutProps) {
  const location = useLocation();
  const [scrolled, setScrolled] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  useEffect(() => {
    const handleScroll = () => setScrolled(window.scrollY > 10);
    window.addEventListener("scroll", handleScroll, { passive: true });
    return () => window.removeEventListener("scroll", handleScroll);
  }, []);

  useEffect(() => {
    setMobileMenuOpen(false);
  }, [location.pathname]);

  return (
    <div className="min-h-screen flex flex-col">

      {/* ── Premium Navbar ─────────────────────────────── */}
      <header className={`sticky top-0 z-50 transition-all duration-300 ${
        scrolled
          ? "bg-white/80 backdrop-blur-xl border-b border-gray-200/50 shadow-[0_1px_3px_rgba(0,0,0,0.04)]"
          : "bg-transparent"
      }`}>
        <div className="container">
          <div className="flex items-center justify-between h-16">

            {/* Brand */}
            <Link to="/" className="flex items-center gap-3 group">
              <div className="relative">
                <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-emerald-400 via-emerald-500 to-green-600 flex items-center justify-center shadow-lg shadow-emerald-500/20 group-hover:shadow-emerald-500/30 transition-all duration-300 group-hover:scale-105">
                  <Leaf className="h-5 w-5 text-white" />
                </div>
                <span className="absolute -top-0.5 -right-0.5 w-2.5 h-2.5 rounded-full bg-emerald-400 border-2 border-white animate-pulse-soft" />
              </div>
              <div className="leading-none">
                <span className="text-base font-extrabold text-gray-900 tracking-tight">PlantCare</span>
                <span className="block text-[10px] font-semibold tracking-[0.15em] uppercase gradient-text">AI Detection</span>
              </div>
            </Link>

            {/* Desktop Nav */}
            <nav className="hidden sm:flex items-center gap-1">
              {[
                { name: "Detect", href: "/", icon: Scan },
                { name: "About",  href: "/about", icon: Info },
              ].map(({ name, href, icon: Icon }) => {
                const active = location.pathname === href;
                return (
                  <Link key={name} to={href} className={`relative ${active ? "nav-link-active" : "nav-link-idle"}`}>
                    <Icon className="h-4 w-4" />
                    {name}
                  </Link>
                );
              })}
            </nav>

            {/* Mobile menu button */}
            <button
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              className="sm:hidden p-2 rounded-xl text-gray-500 hover:text-gray-900 hover:bg-gray-100 transition-colors"
            >
              {mobileMenuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>

          {/* Mobile Nav dropdown */}
          {mobileMenuOpen && (
            <div className="sm:hidden pb-4 animate-fade-in">
              <nav className="flex flex-col gap-1">
                {[
                  { name: "Detect", href: "/", icon: Scan },
                  { name: "About",  href: "/about", icon: Info },
                ].map(({ name, href, icon: Icon }) => {
                  const active = location.pathname === href;
                  return (
                    <Link key={name} to={href} className={`${active ? "nav-link-active" : "nav-link-idle"} w-full`}>
                      <Icon className="h-4 w-4" />
                      {name}
                    </Link>
                  );
                })}
              </nav>
            </div>
          )}
        </div>
      </header>

      {/* ── Page Content ─────────────────────────────── */}
      <main className="flex-1">{children}</main>

      {/* ── Premium Footer ───────────────────────────── */}
      <footer className="relative overflow-hidden">
        {/* Background */}
        <div className="absolute inset-0 bg-gray-950" />
        <div className="absolute inset-0 bg-gradient-to-b from-gray-950 via-gray-900/80 to-gray-950" />
        <div className="absolute top-0 left-1/2 -translate-x-1/2 w-[800px] h-[400px] bg-gradient-to-b from-emerald-500/5 to-transparent rounded-full blur-3xl" />

        <div className="relative container">
          {/* CTA Section */}
          <div className="py-16 border-b border-white/5">
            <div className="max-w-2xl mx-auto text-center space-y-5">
              <div className="inline-flex items-center gap-2 bg-white/5 border border-white/10 text-emerald-400 text-xs font-semibold uppercase tracking-wider px-4 py-1.5 rounded-full">
                <Sparkles className="h-3.5 w-3.5" /> Powered by AI
              </div>
              <h3 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
                Start detecting plant diseases today
              </h3>
              <p className="text-gray-400 text-base leading-relaxed max-w-lg mx-auto">
                Upload a leaf photo and get instant AI-powered diagnosis with expert treatment recommendations.
              </p>
              <Link to="/" className="inline-flex items-center gap-2.5 bg-gradient-to-r from-emerald-500 to-green-600 text-white font-semibold px-7 py-3 rounded-xl shadow-lg shadow-emerald-500/20 hover:shadow-emerald-500/30 hover:-translate-y-0.5 transition-all duration-200">
                Get Started Free <ArrowRight className="h-4 w-4" />
              </Link>
            </div>
          </div>

          {/* Footer Grid */}
          <div className="py-12 grid grid-cols-1 md:grid-cols-12 gap-10">

            {/* Brand col */}
            <div className="md:col-span-5 space-y-4">
              <div className="flex items-center gap-2.5">
                <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-emerald-400 to-green-600 flex items-center justify-center">
                  <Leaf className="h-4 w-4 text-white" />
                </div>
                <span className="font-extrabold text-white text-lg">PlantCare AI</span>
              </div>
              <p className="text-sm text-gray-500 leading-relaxed max-w-sm">
                AI-powered plant disease detection helping farmers protect their crops with instant, reliable diagnosis and expert treatment plans.
              </p>
            </div>

            {/* Links col */}
            <div className="md:col-span-3">
              <p className="text-xs font-semibold uppercase tracking-wider text-gray-500 mb-4">Product</p>
              <ul className="space-y-2.5 text-sm">
                <li><Link to="/" className="text-gray-400 hover:text-white transition-colors duration-200">Disease Detection</Link></li>
                <li><Link to="/about" className="text-gray-400 hover:text-white transition-colors duration-200">About Project</Link></li>
              </ul>
            </div>

            {/* Supported col */}
            <div className="md:col-span-4">
              <p className="text-xs font-semibold uppercase tracking-wider text-gray-500 mb-4">Supported Plants</p>
              <div className="flex flex-wrap gap-2">
                {[
                  { name: "Apple", emoji: "🍎" },
                  { name: "Corn", emoji: "🌽" },
                  { name: "Grape", emoji: "🍇" },
                  { name: "Potato", emoji: "🥔" },
                  { name: "Tomato", emoji: "🍅" },
                ].map(p => (
                  <span key={p.name} className="inline-flex items-center gap-1.5 bg-white/5 border border-white/10 text-gray-400 text-xs px-3 py-1.5 rounded-lg hover:bg-white/10 hover:text-white transition-all duration-200 cursor-default">
                    <span>{p.emoji}</span> {p.name}
                  </span>
                ))}
              </div>
            </div>
          </div>

          {/* Bottom bar */}
          <div className="py-6 border-t border-white/5 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-gray-600">
            <p>Made with <span className="text-red-400">&#9829;</span> by <span className="text-gray-400 font-medium">Satveer, Satvik &amp; Vikas</span></p>
            <p>&copy; {new Date().getFullYear()} PlantCare AI &middot; All rights reserved</p>
          </div>
        </div>
      </footer>

    </div>
  );
}
