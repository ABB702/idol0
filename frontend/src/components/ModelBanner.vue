<script setup lang="ts">
// 全局模型横幅：嵌入模型未就绪时在顶部提示，并提供前往设置的入口。
import { computed } from "vue";
import { NAlert, NButton } from "naive-ui";
import { useRouter } from "vue-router";
import { useModelsStore } from "@/stores/models";

const models = useModelsStore();
const router = useRouter();

const embedding = computed(() => models.statuses["bge-m3"]);
const show = computed(() => embedding.value != null && embedding.value.state !== "已就绪");
const text = computed(() => `嵌入模型（bge-m3）当前状态：${embedding.value?.state ?? "未知"}`);
</script>

<template>
  <NAlert v-if="show" type="warning" :show-icon="true" class="model-banner">
    {{ text }}
    <NButton text size="small" type="primary" @click="router.push('/settings')">前往设置</NButton>
  </NAlert>
</template>

<style scoped>
.model-banner {
  border-radius: 0;
}
</style>
