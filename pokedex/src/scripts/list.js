/**
 * Dynamic Pokedex grid controller with live search, filter tabs,
 * localStorage/BroadcastChannel auto-unlocking, and demo controls.
 */
(function () {
  'use strict';

  document.addEventListener('DOMContentLoaded', function () {
    const $pokemonList = document.getElementById('pokemon-list');
    const $backToTopBtn = document.getElementById('back-to-top');
    const $searchForm = document.getElementById('search-form');
    const $searchInput = document.getElementById('search-input');
    const $progressLabel = document.getElementById('progress-label');
    const $progressFill = document.getElementById('progress-bar-fill');
    const $unlockAllBtn = document.getElementById('unlock-all-btn');
    const $resetBtn = document.getElementById('reset-btn');
    const $iotBtn = document.getElementById('iottalk-sync-btn');

    let currentFilter = 'all';
    let searchTerm = '';

    function capitalize(str) {
      return str.charAt(0).toUpperCase() + str.slice(1);
    }

    function renderGrid() {
      const unlockedSet = new Set(window.PokedexSync ? window.PokedexSync.getUnlocked() : []);
      const total = window.ANIMALS_DATA.length;
      const unlockedCount = window.ANIMALS_DATA.filter((a) => unlockedSet.has(a.id)).length;

      if ($progressLabel) {
        $progressLabel.textContent = `Unlocked: ${unlockedCount} / ${total}`;
      }
      if ($progressFill) {
        $progressFill.style.width = `${Math.round((unlockedCount / total) * 100)}%`;
      }

      const query = searchTerm.trim().toLowerCase();
      const filtered = window.ANIMALS_DATA.filter((animal) => {
        const isUnlocked = unlockedSet.has(animal.id);
        if (currentFilter === 'unlocked' && !isUnlocked) return false;
        if (currentFilter === 'locked' && isUnlocked) return false;
        if (query) {
          return (
            animal.name.toLowerCase().includes(query) ||
            animal.zhName.includes(query) ||
            String(animal.number) === query ||
            animal.types.some((t) => t.includes(query))
          );
        }
        return true;
      });

      if (filtered.length === 0) {
        $pokemonList.innerHTML = `
          <div class="empty-state">
            <p>No animals match your filter. Detect animals in the <a href="../index.html">Animal Detector</a> or press Enter to search PokeAPI!</p>
          </div>
        `;
        return;
      }

      $pokemonList.innerHTML = filtered
        .map((animal) => {
          const isUnlocked = unlockedSet.has(animal.id);
          const typeIcons = animal.types
            .map((t) => {
              const imgName = capitalize(t);
              return `<li><img src="src/images/pokemon-types/${imgName}.png" alt="${t}" title="${imgName}" loading="lazy" /></li>`;
            })
            .join('');

          return `
            <a
              class="card-container ${isUnlocked ? 'is-unlocked' : 'is-locked'}"
              id="${animal.className}"
              href="details.html?animal=${encodeURIComponent(animal.id)}"
              data-animal-id="${animal.id}"
            >
              <span class="poke-number">#${animal.number}</span>
              <span class="lock-badge">${isUnlocked ? '★' : '🔒'}</span>
              <img class="card-art" src="${animal.image}" alt="${animal.name}" loading="lazy" />
              <h2 class="poke-name">${animal.name} <small>${animal.zhName}</small></h2>
              <ul class="poke-types">${typeIcons}</ul>
            </a>
          `;
        })
        .join('');
    }

    window.refreshPokedexGrid = renderGrid;
    renderGrid();

    if (window.PokedexSync) {
      window.PokedexSync.subscribe(renderGrid);
    }

    // Filter buttons
    document.querySelectorAll('[data-filter]').forEach((btn) => {
      btn.addEventListener('click', () => {
        currentFilter = btn.getAttribute('data-filter');
        document.querySelectorAll('[data-filter]').forEach((b) => b.classList.remove('is-active'));
        btn.classList.add('is-active');
        renderGrid();
      });
    });

    // Live search filtering
    if ($searchInput) {
      $searchInput.addEventListener('input', () => {
        searchTerm = $searchInput.value;
        renderGrid();
      });
    }

    if ($searchForm) {
      $searchForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const q = ($searchInput ? $searchInput.value : '').trim().toLowerCase();
        if (!q) return;
        const localMatch = window.findAnimal(q);
        if (localMatch) {
          window.location.href = `details.html?animal=${encodeURIComponent(localMatch.id)}`;
        } else {
          window.location.href = `details.html?name=${encodeURIComponent(q)}`;
        }
      });
    }

    // Demo utility buttons
    if ($unlockAllBtn) {
      $unlockAllBtn.addEventListener('click', () => {
        if (window.PokedexSync) {
          window.PokedexSync.unlockMany(window.ANIMALS_DATA.map((a) => a.id));
        }
        renderGrid();
      });
    }

    if ($resetBtn) {
      $resetBtn.addEventListener('click', () => {
        if (window.PokedexSync) {
          window.PokedexSync.resetAll();
        }
        renderGrid();
      });
    }

    if ($iotBtn && window.PokedexIoTtalk) {
      $iotBtn.addEventListener('click', () => {
        if (window.PokedexIoTtalk.isConnected()) {
          window.PokedexIoTtalk.disconnect(() => {
            $iotBtn.textContent = 'IoTtalk: OFF';
            $iotBtn.classList.remove('is-active');
          });
        } else {
          window.PokedexIoTtalk.connect(null, (state) => {
            if (state === 'connecting') {
              $iotBtn.textContent = 'IoTtalk: ...';
            } else if (state === 'connected') {
              $iotBtn.textContent = 'IoTtalk: ON';
              $iotBtn.classList.add('is-active');
            } else {
              $iotBtn.textContent = 'IoTtalk: Retry';
              $iotBtn.classList.remove('is-active');
            }
          });
        }
      });
    }

    // Back-to-top button
    if ($backToTopBtn) {
      $backToTopBtn.addEventListener('click', () => {
        window.scrollTo({ top: 0, behavior: 'smooth' });
      });

      window.addEventListener(
        'scroll',
        () => {
          const visible = window.scrollY > 180;
          $backToTopBtn.classList.toggle('is-visible', visible);
        },
        { passive: true }
      );
    }
  });
})();
