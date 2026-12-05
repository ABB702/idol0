import { createRouter, createWebHashHistory, type RouteRecordRaw } from "vue-router";

// 生产环境运行在 Electron file:// / app:// 下，使用 hash 路由避免 history 模式的路径问题。
const routes: RouteRecordRaw[] = [
  { path: "/", redirect: "/chat" },
  { path: "/chat", name: "chat", component: () => import("@/views/ChatView.vue") },
  { path: "/knowledge", name: "knowledge", component: () => import("@/views/KnowledgeView.vue") },
  { path: "/reports", name: "reports", component: () => import("@/views/ReportsView.vue") },
  { path: "/evals", name: "evals", component: () => import("@/views/EvalStats.vue") },
  { path: "/settings", name: "settings", component: () => import("@/views/SettingsView.vue") },
];

export const router = createRouter({
  history: createWebHashHistory(),
  routes,
});
