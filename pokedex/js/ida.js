/**
 * Opt-in IoTtalk receiver for the Pokedex page.
 * Shares ../iottalk/{csmapi,dan,dai}.js (zero jQuery, zero duplicate scripts).
 */
(function (global) {
  'use strict';

  var DEFAULT_ENDPOINT = 'https://6.iottalk.tw';
  var activeSession = null;

  function connect(endpoint, onStatus) {
    if (activeSession) {
      if (onStatus) onStatus('connected');
      return;
    }

    var target = endpoint || DEFAULT_ENDPOINT;
    csmapi.set_endpoint(target);

    var old_data = '';

    function to_organizer(data) {
      var animal = Array.isArray(data) ? data[0] : data;
      if (!animal || animal === old_data || animal === 'waiting picture' || animal === 'waiting for inference...') {
        return;
      }
      old_data = animal;
      if (global.PokedexSync) {
        global.PokedexSync.unlock(animal);
      }
      if (typeof global.refreshPokedexGrid === 'function') {
        global.refreshPokedexGrid();
      }
    }

    var profile = {
      dm_name: 'awesome_animal',
      odf_list: [to_organizer],
      d_name: 'PokeAnimal_Pokedex',
    };

    var ida = {
      ida_init: function (result) {
        var ok = result && result !== 'register failed';
        if (!ok) activeSession = null;
        if (onStatus) onStatus(ok ? 'connected' : 'failed');
      },
    };

    if (onStatus) onStatus('connecting');
    activeSession = dai(profile, ida);
  }

  function disconnect(onStatus) {
    if (activeSession) {
      activeSession.deregister();
      activeSession = null;
    }
    if (onStatus) onStatus('disconnected');
  }

  global.PokedexIoTtalk = {
    connect: connect,
    disconnect: disconnect,
    isConnected: function () {
      return Boolean(activeSession && dan.is_registered());
    },
  };

  document.addEventListener('DOMContentLoaded', function () {
    var params = new URLSearchParams(window.location.search);
    if (params.get('iottalk') === '1') {
      connect(params.get('endpoint') || DEFAULT_ENDPOINT);
    }
  });
})(window);
