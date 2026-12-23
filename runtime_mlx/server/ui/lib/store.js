/**
 * Minimal reactive pub/sub store. Zero framework dependencies or proxy magic.
 */
export function createStore(initialState) {
  let state = { ...initialState };
  const listeners = new Set();

  return {
    get() {
      return state;
    },

    set(partial) {
      const next = typeof partial === "function" ? partial(state) : partial;
      if (!next || next === state) return state;
      let changed = false;
      for (const key of Object.keys(next)) {
        if (!Object.is(state[key], next[key])) {
          changed = true;
          break;
        }
      }
      if (!changed) return state;
      state = { ...state, ...next };
      for (const listener of listeners) {
        listener(state);
      }
      return state;
    },

    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}
