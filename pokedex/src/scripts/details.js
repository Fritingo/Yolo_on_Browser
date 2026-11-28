/**
 * Pokedex details page controller.
 * Renders all 19 local animals instantaneously, supports keyboard & arrow navigation,
 * and gracefully falls back to PokeAPI when searching Pokemon names.
 */
(function () {
  'use strict';

  document.addEventListener('DOMContentLoaded', function () {
    const $card = document.getElementById('card-details');
    const $arrowLeft = document.getElementById('arrow-left');
    const $arrowRight = document.getElementById('arrow-right');
    const $searchForm = document.getElementById('search-form');
    const $searchInput = document.getElementById('search-input');

    let mode = 'animal'; // 'animal' | 'pokemon'
    let currentId = 1;

    function capitalize(str) {
      return str.charAt(0).toUpperCase() + str.slice(1);
    }

    function renderLoading() {
      $card.style.background = '#fff';
      $card.innerHTML = `<div class="load-animation"><div class="spinner" aria-label="Loading"></div></div>`;
    }

    function renderError(query) {
      document.title = 'Pokedex — Not Found';
      $card.style.background = '#fff';
      $card.innerHTML = `
        <div class="error-card">
          <h1>Not Found</h1>
          <p>Could not find an animal or Pokemon matching "<strong>${String(query).replace(/</g, '&lt;')}</strong>".</p>
          <a href="index.html" class="wiki-link">Return to Pokedex List</a>
        </div>
      `;
    }

    function renderAnimalCard(animal) {
      mode = 'animal';
      currentId = animal.number;
      document.title = `Pokedex — ${animal.name} (${animal.zhName})`;

      const unlockedSet = new Set(window.PokedexSync ? window.PokedexSync.getUnlocked() : []);
      const isUnlocked = unlockedSet.has(animal.id);

      const typesHtml = animal.types
        .map((typeName) => {
          const color = window.TYPE_COLORS[typeName] || '#7B8083';
          const imgName = capitalize(typeName);
          return `
            <li style="border-color: ${color}">
              <img src="src/images/pokemon-types/${imgName}.png" alt="${typeName}" />
              <span style="background-color: ${color}">${typeName}</span>
            </li>
          `;
        })
        .join('');

      $card.style.background = '#fff';
      $card.innerHTML = `
        <header class="card-details-header">
          <div>
            <h1>${animal.name}</h1>
            <p class="animal-sub">${animal.zhName} &middot; ${animal.taxonomy}</p>
          </div>
          <div class="header-right">
            <span class="entry-num">#${animal.number}</span>
            <span class="unlock-pill ${isUnlocked ? 'is-unlocked' : ''}">${isUnlocked ? '★ Unlocked' : '🔒 Locked'}</span>
          </div>
          <ul class="pokemon-types">${typesHtml}</ul>
        </header>

        <div class="pokemon-photo">
          <img src="${animal.image}" alt="${animal.name}" />
        </div>

        <p class="animal-summary">${animal.summary}</p>

        <p class="pokemon-basic-info">
          <span><strong>Weight:</strong> ${animal.weight}</span>
          <span><strong>Height:</strong> ${animal.height}</span>
          <span><strong>Habitat:</strong> ${animal.habitat}</span>
        </p>

        <ul class="pokemon-stats">
          <li>${animal.stats.hp}<p>HP</p></li>
          <li>${animal.stats.atk}<p>Atk</p></li>
          <li>${animal.stats.def}<p>Def</p></li>
          <li>${animal.stats.spAtk}<p>Sp.Atk</p></li>
          <li>${animal.stats.spDef}<p>Sp.Def</p></li>
          <li>${animal.stats.speed}<p>Speed</p></li>
        </ul>

        <div class="card-footer-actions">
          <a class="wiki-link" href="${animal.wikiUrl}" target="_blank" rel="noreferrer noopener">
            More about this animal (Wikipedia)
          </a>
          ${
            !isUnlocked
              ? `<button type="button" class="unlock-now-btn" id="unlock-now-btn">Unlock Entry</button>`
              : ''
          }
        </div>
      `;

      const unlockBtn = document.getElementById('unlock-now-btn');
      if (unlockBtn && window.PokedexSync) {
        unlockBtn.addEventListener('click', () => {
          window.PokedexSync.unlock(animal.id);
          renderAnimalCard(animal);
        });
      }

      updateArrowStates();
    }

    async function renderPokemonFromApi(query) {
      mode = 'pokemon';
      renderLoading();
      try {
        const res = await fetch(`https://pokeapi.co/api/v2/pokemon/${encodeURIComponent(String(query).toLowerCase())}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const pokemon = await res.json();

        currentId = pokemon.id;
        document.title = `Pokedex — ${capitalize(pokemon.name)}`;

        const statsLabels = {
          hp: 'HP',
          attack: 'Atk',
          defense: 'Def',
          'special-attack': 'Sp.Atk',
          'special-defense': 'Sp.Def',
          speed: 'Speed',
        };

        const artwork =
          (pokemon.sprites &&
            pokemon.sprites.other &&
            pokemon.sprites.other['official-artwork'] &&
            pokemon.sprites.other['official-artwork'].front_default) ||
          (pokemon.sprites && pokemon.sprites.front_default) ||
          '';

        const typesHtml = pokemon.types
          .map(({ type }) => {
            const color = window.TYPE_COLORS[type.name] || '#7B8083';
            const imgName = capitalize(type.name);
            return `
              <li style="border-color: ${color}">
                <img src="src/images/pokemon-types/${imgName}.png" alt="${type.name}" />
                <span style="background-color: ${color}">${type.name}</span>
              </li>
            `;
          })
          .join('');

        $card.style.background = '#fff';
        $card.innerHTML = `
          <header class="card-details-header">
            <h1>${pokemon.name}</h1>
            <span class="entry-num">#${pokemon.id}</span>
            <ul class="pokemon-types">${typesHtml}</ul>
          </header>

          <div class="pokemon-photo">
            <img src="${artwork}" alt="${pokemon.name}" />
          </div>

          <p class="pokemon-basic-info">
            <span><strong>Weight:</strong> ${(pokemon.weight / 10).toFixed(1)} kg</span>
            <span><strong>Height:</strong> ${(pokemon.height / 10).toFixed(1)} m</span>
          </p>

          <ul class="pokemon-stats">
            ${pokemon.stats
              .map((item) => `<li>${item.base_stat}<p>${statsLabels[item.stat.name] || item.stat.name}</p></li>`)
              .join('')}
          </ul>

          <div class="card-footer-actions">
            <a class="wiki-link" href="https://www.pokemon.com/us/pokedex/${encodeURIComponent(pokemon.name)}" target="_blank" rel="noreferrer noopener">
              More about this Pokemon
            </a>
          </div>
        `;
        updateArrowStates();
      } catch (err) {
        console.warn('[Pokedex] Failed to fetch Pokemon:', err);
        renderError(query);
      }
    }

    function updateArrowStates() {
      if (mode === 'animal') {
        $arrowLeft.disabled = currentId <= 1;
        $arrowRight.disabled = currentId >= window.ANIMALS_DATA.length;
      } else {
        $arrowLeft.disabled = currentId <= 1;
        $arrowRight.disabled = false;
      }
    }

    function navigateDelta(delta) {
      if (mode === 'animal') {
        const nextNum = currentId + delta;
        if (nextNum < 1 || nextNum > window.ANIMALS_DATA.length) return;
        const animal = window.ANIMALS_DATA[nextNum - 1];
        history.pushState({}, '', `details.html?animal=${encodeURIComponent(animal.id)}`);
        renderAnimalCard(animal);
      } else {
        const nextId = Number(currentId) + delta;
        if (nextId < 1) return;
        history.pushState({}, '', `details.html?pokemon=${nextId}`);
        renderPokemonFromApi(nextId);
      }
    }

    function loadFromLocation() {
      const params = new URLSearchParams(window.location.search);
      const animalParam = params.get('animal');
      const pokemonParam = params.get('pokemon');
      const nameParam = params.get('name');
      const idParam = params.get('id');

      if (animalParam) {
        const found = window.findAnimal(animalParam);
        if (found) {
          renderAnimalCard(found);
        } else {
          renderPokemonFromApi(animalParam);
        }
        return;
      }

      if (pokemonParam) {
        renderPokemonFromApi(pokemonParam);
        return;
      }

      if (nameParam) {
        const found = window.findAnimal(nameParam);
        if (found) {
          renderAnimalCard(found);
        } else {
          renderPokemonFromApi(nameParam);
        }
        return;
      }

      if (idParam) {
        const found = window.findAnimal(idParam);
        if (found) {
          renderAnimalCard(found);
        } else {
          renderPokemonFromApi(idParam);
        }
        return;
      }

      // Default to #1 Duck if opened directly without query params
      renderAnimalCard(window.ANIMALS_DATA[0]);
    }

    $arrowLeft.addEventListener('click', () => navigateDelta(-1));
    $arrowRight.addEventListener('click', () => navigateDelta(1));

    window.addEventListener('keydown', (e) => {
      if (document.activeElement && document.activeElement.tagName === 'INPUT') return;
      if (e.key === 'ArrowLeft') navigateDelta(-1);
      if (e.key === 'ArrowRight') navigateDelta(1);
    });

    window.addEventListener('popstate', loadFromLocation);

    if ($searchForm) {
      $searchForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const q = ($searchInput ? $searchInput.value : '').trim().toLowerCase();
        if (!q) return;
        const found = window.findAnimal(q);
        if (found) {
          history.pushState({}, '', `details.html?animal=${encodeURIComponent(found.id)}`);
          renderAnimalCard(found);
        } else {
          history.pushState({}, '', `details.html?pokemon=${encodeURIComponent(q)}`);
          renderPokemonFromApi(q);
        }
      });
    }

    loadFromLocation();
  });
})();
