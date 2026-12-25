import { AudioLines, BarChart3, BookOpen, Combine, GraduationCap, Hand, LayoutDashboard, MessagesSquare, Speech } from "lucide-react";

export const REPOSITORY =
  "https://github.com/DREESTY/SilentBridge-A-Multimodal-AI-System-for-Accessible-Human-Communication";

export const NAV = [
  { href: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { href: "/translate", label: "Sign translator", icon: Hand },
  { href: "/lip-reading", label: "Lip reading", icon: Speech },
  { href: "/multimodal", label: "Combined input", icon: Combine },
  { href: "/converse", label: "Conversation", icon: MessagesSquare },
  { href: "/learn", label: "Learn ISL", icon: GraduationCap },
  { href: "/insights", label: "Model insights", icon: BarChart3 },
  { href: "/about", label: "How it works", icon: BookOpen },
];

export const MODALITY = {
  sign: { label: "Signing", color: "var(--sign)", icon: Hand },
  lip: { label: "Lip reading", color: "var(--lip)", icon: Speech },
  speech: { label: "Speech", color: "var(--speech)", icon: AudioLines },
  fusion: { label: "Combined", color: "var(--brand)", icon: Combine },
} as const;
