<script setup lang="ts">
// 聊天页：左侧会话列表（新建 / 切换 / 重命名 / 删除），右侧消息流与输入区。
// 生成中禁用发送并显示"停止生成"；输入校验（空白 / 超长阻止发送并保留输入）；
// "强制检索知识库"开关；无 API Key 时阻止发送并提示前往设置。
import { computed, nextTick, ref, watch } from "vue";
import { useRouter } from "vue-router";
import {
  NButton,
  NInput,
  NList,
  NListItem,
  NSwitch,
  NSpace,
  NScrollbar,
  NModal,
  NPopconfirm,
  useMessage,
} from "naive-ui";
import { useChatStore, MessageEmpty, MessageTooLong } from "@/stores/chat";
import { useSettingsStore } from "@/stores/settings";
import { useTraceStore } from "@/stores/trace";
import MessageItem from "@/components/MessageItem.vue";
import TraceDrawer from "@/components/TraceDrawer.vue";

const chat = useChatStore();
const settings = useSettingsStore();
const trace = useTraceStore();
const message = useMessage();
const router = useRouter();

const draft = ref("");
const scrollRef = ref<InstanceType<typeof NScrollbar> | null>(null);
const renameTarget = ref<{ id: string; title: string } | null>(null);

const generating = computed(() => chat.generatingId !== null);
const hasApiKey = computed(() => settings.apiKeyConfigured);

async function scrollToBottom(): Promise<void> {
  await nextTick();
  scrollRef.value?.scrollTo({ top: 999999, behavior: "smooth" });
}

watch(() => chat.messages.length, scrollToBottom);

async function onSend(): Promise<void> {
  if (generating.value) return;
  if (!hasApiKey.value) {
    message.warning("尚未配置 DeepSeek API Key");
    return;
  }
  if (!chat.activeId) {
    await chat.newConversation();
  }
  try {
    const text = draft.value;
    draft.value = "";
    await chat.send(text);
    void scrollToBottom();
  } catch (err) {
    draft.value = draft.value || (err as { input?: string }).input || draft.value;
    if (err instanceof MessageEmpty) message.warning("消息不能为空");
    else if (err instanceof MessageTooLong) message.warning(`消息长度不能超过 ${chat.MAX_MESSAGE_LEN} 字符`);
    else message.error((err as Error).message);
  }
}

function onEnter(e: KeyboardEvent): void {
  if (e.shiftKey) return;
  e.preventDefault();
  void onSend();
}

async function confirmRename(): Promise<void> {
  if (!renameTarget.value) return;
  const { id, title } = renameTarget.value;
  const t = title.trim();
  if (t.length < 1 || t.length > 50) {
    message.warning("标题长度需为 1 至 50 个字符");
    return;
  }
  await chat.rename(id, t);
  renameTarget.value = null;
}
</script>

<template>
  <div class="chat-layout">
    <aside class="sidebar">
      <NButton block type="primary" @click="chat.newConversation()">新建会话</NButton>
      <NScrollbar class="conv-list">
        <NList hoverable clickable>
          <NListItem
            v-for="c in chat.conversations"
            :key="c.id"
            :class="{ active: c.id === chat.activeId }"
            @click="chat.selectConversation(c.id)"
          >
            <div class="conv-row">
              <span class="conv-title">{{ c.title }}</span>
              <NSpace :size="4" @click.stop>
                <NButton text size="tiny" @click="renameTarget = { id: c.id, title: c.title }">重命名</NButton>
                <NPopconfirm @positive-click="chat.remove(c.id)">
                  <template #trigger>
                    <NButton text size="tiny" type="error">删除</NButton>
                  </template>
                  确定删除该会话？此操作不可撤销。
                </NPopconfirm>
              </NSpace>
            </div>
          </NListItem>
        </NList>
      </NScrollbar>
    </aside>

    <section class="main">
      <NScrollbar ref="scrollRef" class="messages">
        <MessageItem
          v-for="m in chat.messages"
          :key="m.id"
          :message="m"
          @retry="chat.retry"
          @open-trace="trace.open"
        />
      </NScrollbar>

      <div class="composer">
        <div class="composer-top">
          <NSwitch v-model:value="chat.forceRetrieval">
            <template #checked>强制检索知识库</template>
            <template #unchecked>强制检索知识库</template>
          </NSwitch>
          <span v-if="!hasApiKey" class="no-key">
            尚未配置 API Key
            <NButton text size="tiny" type="primary" @click="router.push('/settings')">前往设置</NButton>
          </span>
        </div>
        <NInput
          v-model:value="draft"
          type="textarea"
          :autosize="{ minRows: 2, maxRows: 6 }"
          placeholder="输入消息，Enter 发送，Shift+Enter 换行"
          :disabled="generating"
          @keydown.enter="onEnter"
        />
        <div class="composer-actions">
          <NButton v-if="generating" type="warning" @click="chat.stop()">停止生成</NButton>
          <NButton v-else type="primary" :disabled="!hasApiKey" @click="onSend">发送</NButton>
        </div>
      </div>
    </section>

    <NModal
      :show="renameTarget !== null"
      preset="dialog"
      title="重命名会话"
      positive-text="确定"
      negative-text="取消"
      @positive-click="confirmRename"
      @negative-click="renameTarget = null"
      @close="renameTarget = null"
    >
      <NInput v-if="renameTarget" v-model:value="renameTarget.title" maxlength="50" show-count />
    </NModal>

    <TraceDrawer />
  </div>
</template>

<style scoped>
.chat-layout {
  display: flex;
  height: 100%;
}
.sidebar {
  width: 260px;
  border-right: 1px solid var(--n-border-color, #eee);
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.conv-list {
  flex: 1;
}
.conv-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  width: 100%;
  gap: 8px;
}
.conv-title {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.active {
  background: var(--n-color-target, #eef3ff);
}
.main {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.messages {
  flex: 1;
  padding: 16px 24px;
}
.composer {
  border-top: 1px solid var(--n-border-color, #eee);
  padding: 12px 24px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.composer-top {
  display: flex;
  align-items: center;
  gap: 16px;
}
.no-key {
  color: #d03050;
  font-size: 13px;
}
.composer-actions {
  display: flex;
  justify-content: flex-end;
}
</style>
