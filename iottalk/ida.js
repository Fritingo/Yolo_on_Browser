/**
 * ida - Opt-in IoTtalk bridge for the Animal Detector.
 * Connects only when requested via ?iottalk=1 or IoTtalkBridge.connect(),
 * avoiding unnecessary failing network calls during offline/standalone use.
 */
(function (global) {
  'use strict';

  var DEFAULT_ENDPOINT = 'https://6.iottalk.tw';
  var latestPrediction = '';
  var activeSession = null;

  function setPrediction(label) {
    latestPrediction = label || '';
  }

  function connect(endpoint, onStatus) {
    if (activeSession) {
      if (onStatus) onStatus('connected', csmapi.get_endpoint());
      return;
    }

    var target = endpoint || DEFAULT_ENDPOINT;
    csmapi.set_endpoint(target);

    var old_data = '';
    function predict_animal() {
      return latestPrediction || undefined;
    }
    function to_organizer(data) {
      var new_data = Array.isArray(data) ? data[0] : data;
      if (new_data && new_data !== old_data) {
        old_data = new_data;
        if (global.PokedexSync) {
          global.PokedexSync.unlock(new_data);
        }
      }
    }

    var profile = {
      dm_name: 'awesome_animal',
      idf_list: [predict_animal],
      odf_list: [to_organizer],
      d_name: 'PokeAnimal_Detector',
    };

    var ida = {
      ida_init: function (result) {
        var ok = result && result !== 'register failed';
        if (!ok) activeSession = null;
        if (onStatus) onStatus(ok ? 'connected' : 'failed', result);
      },
    };

    if (onStatus) onStatus('connecting', target);
    activeSession = dai(profile, ida);
  }

  function disconnect(onStatus) {
    if (activeSession) {
      activeSession.deregister();
      activeSession = null;
    }
    if (onStatus) onStatus('disconnected', '');
  }

  global.IoTtalkBridge = {
    DEFAULT_ENDPOINT: DEFAULT_ENDPOINT,
    connect: connect,
    disconnect: disconnect,
    setPrediction: setPrediction,
    isConnected: function () {
      return Boolean(activeSession && dan.is_registered());
    },
  };

  // Auto-connect only when explicitly requested via URL query (?iottalk=1)
  document.addEventListener('DOMContentLoaded', function () {
    var params = new URLSearchParams(window.location.search);
    if (params.get('iottalk') === '1') {
      connect(params.get('endpoint') || DEFAULT_ENDPOINT);
    }
  });
})(window);
