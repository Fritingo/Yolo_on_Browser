/**
 * PokedexSync - Persists unlocked animals in localStorage and syncs in real time
 * across browser tabs via BroadcastChannel (zero server required).
 */
(function (global) {
  'use strict';

  const STORAGE_KEY = 'pokeanimal_unlocked_v1';
  const CHANNEL_NAME = 'pokeanimal_sync_v1';
  let channel = null;

  try {
    if (typeof BroadcastChannel !== 'undefined') {
      channel = new BroadcastChannel(CHANNEL_NAME);
    }
  } catch (_) {
    channel = null;
  }

  function normalizeId(name) {
    return String(name || '').trim().toLowerCase();
  }

  function getUnlocked() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed.map(normalizeId) : [];
    } catch (_) {
      return [];
    }
  }

  function saveUnlocked(ids) {
    const unique = Array.from(new Set(ids.map(normalizeId).filter(Boolean)));
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(unique));
    } catch (_) {
      // Ignore storage quota / private mode errors
    }
    return unique;
  }

  function unlock(animalName) {
    const id = normalizeId(animalName);
    if (!id) return false;
    const current = getUnlocked();
    const isNew = !current.includes(id);
    if (isNew) {
      current.push(id);
      saveUnlocked(current);
    }
    if (channel) {
      try {
        channel.postMessage({ type: 'unlock', id, isNew });
      } catch (_) {}
    }
    return isNew;
  }

  function unlockMany(animalNames) {
    const current = new Set(getUnlocked());
    const newlyUnlocked = [];
    for (const name of animalNames) {
      const id = normalizeId(name);
      if (id && !current.has(id)) {
        current.add(id);
        newlyUnlocked.push(id);
      }
    }
    if (newlyUnlocked.length > 0) {
      saveUnlocked(Array.from(current));
      if (channel) {
        try {
          channel.postMessage({ type: 'unlock_many', ids: newlyUnlocked });
        } catch (_) {}
      }
    }
    return newlyUnlocked;
  }

  function resetAll() {
    saveUnlocked([]);
    if (channel) {
      try {
        channel.postMessage({ type: 'reset' });
      } catch (_) {}
    }
  }

  function subscribe(callback) {
    if (channel) {
      channel.addEventListener('message', (event) => {
        callback(event.data, getUnlocked());
      });
    }
    window.addEventListener('storage', (event) => {
      if (event.key === STORAGE_KEY) {
        callback({ type: 'storage' }, getUnlocked());
      }
    });
  }

  global.PokedexSync = {
    normalizeId,
    getUnlocked,
    saveUnlocked,
    unlock,
    unlockMany,
    resetAll,
    subscribe,
  };
})(window);
