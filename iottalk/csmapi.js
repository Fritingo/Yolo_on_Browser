/**
 * csmapi - Modern fetch-based IoTtalk CSM API client (no jQuery dependency).
 */
var csmapi = (function () {
  'use strict';

  var ENDPOINT = null;

  function set_endpoint(endpoint) {
    ENDPOINT = endpoint ? String(endpoint).replace(/\/+$/, '') : null;
  }

  function get_endpoint() {
    return ENDPOINT;
  }

  function register(mac_addr, profile, callback) {
    if (!ENDPOINT) {
      if (callback) callback(false);
      return;
    }
    fetch(ENDPOINT + '/' + mac_addr, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json; charset=utf-8' },
      body: JSON.stringify({ profile: profile }),
    })
      .then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.json();
      })
      .then(function (result) {
        if (callback) callback(true, result.d_name, result.password || '');
      })
      .catch(function () {
        if (callback) callback(false);
      });
  }

  function deregister(mac_addr, callback) {
    if (!ENDPOINT) {
      if (callback) callback(false);
      return;
    }
    fetch(ENDPOINT + '/' + mac_addr, {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json; charset=utf-8' },
      keepalive: true,
    })
      .then(function (res) {
        if (callback) callback(res.ok);
      })
      .catch(function () {
        if (callback) callback(false);
      });
  }

  function pull(mac_addr, password, odf_name, callback) {
    if (!ENDPOINT) {
      if (callback) callback([], new Error('No endpoint configured'));
      return;
    }
    fetch(ENDPOINT + '/' + mac_addr + '/' + odf_name, {
      method: 'GET',
      headers: {
        'Content-Type': 'application/json; charset=utf-8',
        'password-key': password || '',
      },
    })
      .then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.text();
      })
      .then(function (text) {
        var obj = typeof text === 'string' ? JSON.parse(text) : text;
        if (callback) callback((obj && obj.samples) || []);
      })
      .catch(function (error) {
        if (callback) callback([], error);
      });
  }

  function push(mac_addr, password, idf_name, data, callback) {
    if (!ENDPOINT) {
      if (callback) callback(false);
      return;
    }
    fetch(ENDPOINT + '/' + mac_addr + '/' + idf_name, {
      method: 'PUT',
      headers: {
        'Content-Type': 'application/json; charset=utf-8',
        'password-key': password || '',
      },
      body: JSON.stringify({ data: data }),
    })
      .then(function (res) {
        if (callback) callback(res.ok);
      })
      .catch(function () {
        if (callback) callback(false);
      });
  }

  return {
    set_endpoint: set_endpoint,
    get_endpoint: get_endpoint,
    register: register,
    deregister: deregister,
    pull: pull,
    push: push,
  };
})();
