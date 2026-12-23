import { h } from "../lib/dom.js";
import { fmtRelativeTime, shortModelName } from "../lib/format.js";
import { Button, EmptyState, ListItem, createDrawer } from "../primitives/index.js";

export function createChatsDrawer({
  confirmDialog,
  onSelectChat,
  onNewChat,
  onRenameChat,
  onDeleteChat,
  onSearch,
  onLoadMore,
  onClose,
}) {
  let editingId = null;
  let searchTimer = null;
  let currentQuery = "";
  let latestState = null;

  const newChatBtn = Button({
    label: "New chat",
    iconName: "compose",
    variant: "secondary",
    size: "sm",
    onClick: () => {
      drawer.close({ silent: true });
      if (typeof onNewChat === "function") onNewChat();
    },
  });

  const drawer = createDrawer({
    id: "chats-drawer",
    title: "Chats",
    side: "left",
    headerActions: newChatBtn,
    onClose: () => {
      clearSearchTimer();
      editingId = null;
      if (typeof onClose === "function") onClose();
    },
  });

  const searchInput = h("input", {
    id: "chatSearch",
    type: "search",
    className: "field__control chats-search__input",
    placeholder: "Search chats…",
    autocomplete: "off",
    "aria-label": "Search chats",
    onInput: (e) => {
      currentQuery = e.target.value;
      clearSearchTimer();
      searchTimer = setTimeout(() => {
        searchTimer = null;
        if (typeof onSearch === "function") onSearch(currentQuery);
      }, 180);
    },
  });

  const listHost = h("div", { className: "chats-list" });
  const moreHost = h("div", { className: "chats-more" });

  drawer.body.replaceChildren(
    h("div", { className: "chats-search" }, searchInput),
    listHost,
    moreHost,
  );

  function clearSearchTimer() {
    if (searchTimer !== null) {
      clearTimeout(searchTimer);
      searchTimer = null;
    }
  }

  function render(state) {
    latestState = state;
    if (!drawer.isOpen()) return;

    const {
      connection,
      concealed,
      conversations = [],
      conversationsTotal = 0,
      conversationsLoading = false,
      activeConversationId = null,
    } = state;

    if (concealed || connection === "key") {
      listHost.replaceChildren();
      moreHost.replaceChildren();
      return;
    }

    if (conversationsLoading && !conversations.length) {
      listHost.replaceChildren(h("p", { className: "muted-note" }, "Loading…"));
      moreHost.replaceChildren();
      return;
    }

    if (!conversations.length) {
      listHost.replaceChildren(
        EmptyState({
          iconName: "chats",
          title: currentQuery.trim() ? "No matching chats" : "No chats yet",
        }),
      );
      moreHost.replaceChildren();
      return;
    }

    const rows = conversations.map((conv) => {
      const isEditing = editingId === conv.id;
      const meta = [
        fmtRelativeTime(conv.updated_at),
        conv.model_id ? shortModelName(conv.model_id) : null,
      ];

      return ListItem({
        title: conv.title || "New chat",
        meta,
        active: conv.id === activeConversationId,
        editing: isEditing,
        onSelect: () => {
          editingId = null;
          if (typeof onSelectChat === "function") onSelectChat(conv.id);
          drawer.close({ silent: true });
        },
        onCommitEdit: async (nextTitle) => {
          editingId = null;
          if (typeof onRenameChat === "function") await onRenameChat(conv.id, nextTitle);
          if (latestState) render(latestState);
        },
        onCancelEdit: () => {
          editingId = null;
          if (latestState) render(latestState);
        },
        actions: [
          Button({
            iconName: "edit",
            variant: "ghost",
            size: "sm",
            ariaLabel: `Rename ${conv.title || "chat"}`,
            title: "Rename",
            onClick: (e) => {
              e.stopPropagation();
              editingId = conv.id;
              if (latestState) render(latestState);
            },
          }),
          Button({
            iconName: "trash",
            variant: "ghost",
            size: "sm",
            ariaLabel: `Delete ${conv.title || "chat"}`,
            title: "Delete",
            onClick: async (e) => {
              e.stopPropagation();
              const ok = await confirmDialog.confirm({
                title: "Delete chat?",
                body: conv.title || "Untitled chat",
                confirmLabel: "Delete",
                tone: "danger",
              });
              if (ok && typeof onDeleteChat === "function") {
                await onDeleteChat(conv.id);
              }
            },
          }),
        ],
      });
    });

    listHost.replaceChildren(...rows);

    if (conversations.length < conversationsTotal) {
      moreHost.replaceChildren(
        Button({
          label: conversationsLoading ? "Loading…" : "Load more",
          variant: "secondary",
          size: "sm",
          disabled: conversationsLoading,
          onClick: () => {
            if (typeof onLoadMore === "function") onLoadMore(currentQuery);
          },
        }),
      );
    } else {
      moreHost.replaceChildren();
    }
  }

  return {
    ...drawer,
    render,
    clearSearch() {
      clearSearchTimer();
      currentQuery = "";
      searchInput.value = "";
      editingId = null;
    },
    getQuery: () => currentQuery,
  };
}
