<script setup lang="ts">
// 单条消息渲染：用户消息纯文本；assistant 消息 Markdown + 路径标签 + 引用 + 评测面板 +
// 错误与重试 + "已中断"标识。调试显示开启时提供"查看执行轨迹"入口（发出 open-trace 事件）。
import { computed } from "vue";
import { NButton, NTag, NSpace } from "naive-ui";
import { renderMarkdown } from "@/markdown/render";
import RouteBadge from "./RouteBadge.vue";
import CitationList from "./CitationList.vue";
import EvalPanel from "./EvalPanel.vue";
import type { ChatMessage } from "@/stores/chat";
import { useSettingsStore } from "@/stores/settings";

const props = defineProps<{ message: ChatMessage }>();
const emit = defineEmits<{
  (e: "retry", id: string): void;
  (e: "open-trace", id: string): void;
}>();

const settings = useSettingsStore();

const isUser = computed(() => props.message.role === "user");
const validNumbers = computed(() => props.message.citations.map((c) => c.n));
const html = computed(() => renderMarkdown(props.message.content, validNumbers.value));

const interrupted = computed(() => props.message.status === "interrupted");
const failed = computed(() => props.message.status === "failed");
const completed = computed(() => props.message.status === "completed");
const showTrace = computed(
  () => settings.debugDisplay && !isUser.value && !props.message.id.startsWith("local-"),
);
</script>

<template>
  <div class="message" :class="isUser ? 'from-user' : 'from-assistant'">
    <div class="bubble">
      <!-- 用户消息：纯文本 -->
      <template v-if="isUser">
        <div class="user-text">{{ message.content }}</div>
      </template>

      <!-- assistant 消息 -->
      <template v-else>
        <div class="meta-row">
          <RouteBadge :answer-path="message.answer_path" />
          <NTag v-if="interrupted" size="small" type="warning">已中断</NTag>
          <NButton
            v-if="showTrace"
            text
            size="tiny"
            class="trace-btn"
            @click="emit('open-trace', message.id)"
          >
            查看执行轨迹
          </NButton>
        </div>

        <div v-if="message.content" class="markdown-body" v-html="html" />
        <div v-else-if="message.streaming" class="placeholder">正在生成……</div>

        <CitationList v-if="completed" :citations="message.citations" />

        <div v-if="failed" class="error-row">
          <NSpace align="center">
            <NTag type="error" size="small">{{ message.error_category ?? "错误" }}</NTag>
            <span class="error-msg">{{ message.error_message ?? "回复生成失败" }}</span>
            <NButton size="small" @click="emit('retry', message.id)">重试</NButton>
          </NSpace>
        </div>

        <EvalPanel v-if="!message.streaming && !message.id.startsWith('local-')" :message="message" />
      </template>
    </div>
  </div>
</template>

<style scoped>
.message {
  display: flex;
  margin: 12px 0;
}
.from-user {
  justify-content: flex-end;
}
.bubble {
  max-width: 80%;
  padding: 10px 14px;
  border-radius: 10px;
  background: var(--n-color, #f5f5f5);
}
.from-user .bubble {
  background: var(--n-color-target, #e6f0ff);
}
.user-text {
  white-space: pre-wrap;
  word-break: break-word;
}
.meta-row {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}
.trace-btn {
  margin-left: auto;
}
.placeholder {
  color: var(--n-text-color-3, #999);
}
.error-row {
  margin-top: 8px;
}
.error-msg {
  color: #d03050;
  font-size: 13px;
}
</style>
