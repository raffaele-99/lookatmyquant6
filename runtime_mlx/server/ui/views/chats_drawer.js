import { h } from "../lib/dom.js";
import { fmtRelativeTime, shortModelName } from "../lib/format.js";
import { attachSwipeRow, createSwipeRowGroup } from "../lib/gestures.js";
import {
  Button,
  EmptyState,
  ListItem,
  createDrawer,
  destroyListItem,
  updateListItem,
} from "../primitives/index.js";

function isFinePointer() {
  return typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    Boolean(window.matchMedia("(hover: hover) and (pointer: fine)").matches);
}

export function createChatsDrawer({
  confirmDialog,
  onSelectChat,
  onNewChat,
  onPinChat = null,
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
  let previewing = false;
  let swipeGroup = null;
  const rowsById = new Map();

  function pauseAllRowLights() {
    for (const entry of rowsById.values()) {
      entry.el._listRefs?.activityLight?.setActive(false);
    }
  }

  function handleDeactivate() {
    clearSearchTimer();
    pauseAllRowLights();
    swipeGroup?.closeAll({ instant: true });
    editingId = null;
    previewing = false;
  }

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
    onDeactivate: handleDeactivate,
    onClose: () => {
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
      swipeGroup?.closeAll({ instant: true });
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

  function destroyEntry(entry) {
    if (!entry) return;
    entry.swipe?.destroy();
    destroyListItem(entry.el);
  }

  function destroyAllRows() {
    for (const entry of rowsById.values()) {
      destroyEntry(entry);
    }
    rowsById.clear();
  }

  function attachRowSwipe(entry) {
    if (!swipeGroup || entry.editing || !entry.el._listRefs?.actions) return;
    entry.swipe?.destroy();
    const refs = entry.el._listRefs;
    entry.swipe = attachSwipeRow({
      group: swipeGroup,
      row: entry.el,
      front: refs.front,
      actions: refs.actions,
      toggle: refs.toggle,
      enabled: () => !isFinePointer(),
    });
  }

  function buildRowEntry(conv, { active, isEditing }) {
    const meta = [
      fmtRelativeTime(conv.updated_at),
      conv.model_id ? shortModelName(conv.model_id) : null,
    ];
    const entry = {
      id: conv.id,
      conv,
      editing: isEditing,
      el: null,
      swipe: null,
    };

    const isPinned = Boolean(conv.pinned);
    const pinBtn = Button({
      iconName: "pin",
      variant: "ghost",
      size: "sm",
      className: isPinned ? "list-item__pin-btn list-item__pin-btn--active" : "list-item__pin-btn",
      ariaLabel: isPinned ? `Unpin ${conv.title || "chat"}` : `Pin ${conv.title || "chat"}`,
      title: isPinned ? "Unpin" : "Pin",
      onClick: async (e) => {
        e.stopPropagation();
        const current = entry.conv;
        swipeGroup?.closeAll({ instant: true });
        if (typeof onPinChat === "function") await onPinChat(current.id, !current.pinned);
      },
    });
    const renameBtn = Button({
      iconName: "edit",
      variant: "ghost",
      size: "sm",
      ariaLabel: `Rename ${conv.title || "chat"}`,
      title: "Rename",
      onClick: (e) => {
        e.stopPropagation();
        swipeGroup?.closeAll({ instant: true });
        editingId = entry.conv.id;
        if (latestState) render(latestState);
      },
    });

    const deleteBtn = Button({
      iconName: "trash",
      variant: "ghost",
      size: "sm",
      className: "list-item__delete",
      ariaLabel: `Delete ${conv.title || "chat"}`,
      title: "Delete",
      onClick: async (e) => {
        e.stopPropagation();
        const current = entry.conv;
        const ok = await confirmDialog.confirm({
          title: "Delete chat?",
          body: current.title || "Untitled chat",
          confirmLabel: "Delete",
          tone: "danger",
        });
        if (ok && typeof onDeleteChat === "function") {
          swipeGroup?.closeAll({ instant: true });
          await onDeleteChat(current.id);
        }
      },
    });

    Object.assign(entry, { pinBtn, renameBtn, deleteBtn });
    const el = ListItem({
      id: conv.id,
      title: conv.title || "New chat",
      meta,
      active,
      activeRun: Boolean(conv.has_active_run),
      pinned: isPinned,
      editing: isEditing,
      onSelect: () => {
        if (entry.swipe?.isOpen()) {
          entry.swipe.closeAnimated();
          return;
        }
        editingId = null;
        if (typeof onSelectChat === "function") onSelectChat(entry.conv.id);
        drawer.close({ silent: true });
      },
      onCommitEdit: async (nextTitle) => {
        editingId = null;
        if (typeof onRenameChat === "function") await onRenameChat(entry.conv.id, nextTitle);
        if (latestState) render(latestState);
      },
      onCancelEdit: () => {
        editingId = null;
        if (latestState) render(latestState);
      },
      actions: [pinBtn, renameBtn, deleteBtn],
    });

    // Keyboard handoff: More (keyboard Enter/Space) -> Rename; Escape inside tray -> More.
    const refs = el._listRefs;
    if (refs?.toggle && refs?.actions) {
      refs.toggle.addEventListener("click", (event) => {
        if (event.detail !== 0) return;
        queueMicrotask(() => {
          if (entry.swipe?.isOpen() && renameBtn.isConnected) {
            renameBtn.focus({ preventScroll: true });
          }
        });
      });
      refs.actions.addEventListener("keydown", (event) => {
        if (event.key === "Escape" && entry.swipe?.isOpen()) {
          event.preventDefault();
          event.stopPropagation();
          entry.swipe.closeAnimated();
          queueMicrotask(() => {
            if (refs.toggle.isConnected) refs.toggle.focus({ preventScroll: true });
          });
        }
      });
    }

    entry.el = el;
    attachRowSwipe(entry);
    return entry;
  }

  function reconcileOrder(orderedElements) {
    const curChildren = [...listHost.children];
    let identical = curChildren.length === orderedElements.length;
    if (identical) {
      for (let i = 0; i < curChildren.length; i++) {
        if (curChildren[i] !== orderedElements[i]) {
          identical = false;
          break;
        }
      }
    }
    if (identical) return;

    const wantedSet = new Set(orderedElements);
    for (const child of curChildren) {
      if (!wantedSet.has(child)) child.remove();
    }

    for (let i = 0; i < orderedElements.length; i++) {
      const node = orderedElements[i];
      const currentAtIdx = listHost.children[i];
      if (currentAtIdx !== node) {
        if (currentAtIdx && typeof listHost.insertBefore === "function") {
          listHost.insertBefore(node, currentAtIdx);
        } else {
          listHost.append(node);
        }
      }
    }
  }

  function render(state) {
    latestState = state;
    if (!drawer.isOpen() && !previewing) return;

    const {
      connection,
      concealed,
      conversations = [],
      conversationsTotal = 0,
      conversationsLoading = false,
      activeConversationId = null,
    } = state;

    if (concealed || connection === "key") {
      destroyAllRows();
      listHost.replaceChildren();
      moreHost.replaceChildren();
      return;
    }

    if (conversationsLoading && !conversations.length) {
      destroyAllRows();
      listHost.replaceChildren(h("p", { className: "muted-note" }, "Loading…"));
      moreHost.replaceChildren();
      return;
    }

    if (!conversations.length) {
      destroyAllRows();
      listHost.replaceChildren(
        EmptyState({
          iconName: "chats",
          title: currentQuery.trim() ? "No matching chats" : "No chats yet",
        }),
      );
      moreHost.replaceChildren();
      return;
    }

    const hadExistingRows = rowsById.size > 0;
    const nextIds = new Set(conversations.map((c) => c.id));
    for (const [id, entry] of rowsById.entries()) {
      if (!nextIds.has(id)) {
        destroyEntry(entry);
        entry.el.remove();
        rowsById.delete(id);
      }
    }

    const orderedElements = [];
    for (const conv of conversations) {
      const isEditing = editingId === conv.id;
      const active = conv.id === activeConversationId;
      const meta = [
        fmtRelativeTime(conv.updated_at),
        conv.model_id ? shortModelName(conv.model_id) : null,
      ];

      let entry = rowsById.get(conv.id);
      if (entry && entry.editing === isEditing) {
        entry.conv = conv;
        if (!isEditing) {
          const pinned = Boolean(conv.pinned);
          updateListItem(entry.el, {
            title: conv.title || "New chat",
            meta,
            active,
            activeRun: Boolean(conv.has_active_run),
            pinned,
          });
          if (entry.pinBtn) {
            entry.pinBtn.classList.toggle("list-item__pin-btn--active", pinned);
            entry.pinBtn.setAttribute("aria-label", pinned ? `Unpin ${conv.title || "chat"}` : `Pin ${conv.title || "chat"}`);
            entry.pinBtn.title = pinned ? "Unpin" : "Pin";
            entry.renameBtn.setAttribute("aria-label", `Rename ${conv.title || "chat"}`);
            entry.deleteBtn.setAttribute("aria-label", `Delete ${conv.title || "chat"}`);
          }
        }
      } else {
        if (entry) {
          destroyEntry(entry);
          entry.el.remove();
        }
        entry = buildRowEntry(conv, { active, isEditing });
        rowsById.set(conv.id, entry);
      }
      orderedElements.push(entry.el);
    }

    if (!hadExistingRows) {
      listHost.replaceChildren(...orderedElements);
    } else {
      reconcileOrder(orderedElements);
    }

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

  function preview(state) {
    previewing = true;
    drawer.preview();
    if (state) render(state);
  }

  function cancelPreview() {
    previewing = false;
    drawer.cancelPreview();
  }

  function open(opts) {
    previewing = false;
    drawer.open(opts);
  }

  function attachGestures({ router, edge = null } = {}) {
    drawer.attachGestures({ router, edge });
    if (swipeGroup) {
      swipeGroup.destroy();
      swipeGroup = null;
    }
    if (router) {
      swipeGroup = createSwipeRowGroup({
        router,
        host: listHost,
        scrollEl: drawer.body,
        revealWidth: 148,
      });
      for (const entry of rowsById.values()) {
        attachRowSwipe(entry);
      }
    }
  }

  function setReducedMotion(reduced) {
    const visible = drawer.isOpen() || previewing;
    for (const entry of rowsById.values()) {
      const refs = entry.el._listRefs;
      if (!refs?.activityLight) continue;
      refs.activityLight.setActive(visible && Boolean(entry.conv?.has_active_run), {
        reducedMotion: reduced,
      });
    }
  }

  function destroy() {
    clearSearchTimer();
    destroyAllRows();
    listHost.replaceChildren();
    moreHost.replaceChildren();
    if (swipeGroup) {
      swipeGroup.destroy();
      swipeGroup = null;
    }
    previewing = false;
    drawer.destroy();
  }

  return {
    ...drawer,
    open,
    preview,
    cancelPreview,
    attachGestures,
    setReducedMotion,
    destroy,
    render,
    clearSearch() {
      clearSearchTimer();
      currentQuery = "";
      searchInput.value = "";
      editingId = null;
      swipeGroup?.closeAll({ instant: true });
    },
    getQuery: () => currentQuery,
  };
}
