<script setup lang="ts">
// 回答路径标签：仅显示"直接回答"或"知识库检索"之一（需求 4.4）。
import { computed } from "vue";
import { NTag } from "naive-ui";
import type { AnswerPath } from "@/api/types";

const props = defineProps<{ answerPath: AnswerPath }>();

const label = computed(() => (props.answerPath === "kb" ? "知识库检索" : "直接回答"));
const type = computed<"info" | "success">(() => (props.answerPath === "kb" ? "success" : "info"));
</script>

<template>
  <NTag v-if="answerPath" :type="type" size="small" round>{{ label }}</NTag>
</template>
