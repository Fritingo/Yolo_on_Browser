/**
 * dai - IoTtalk Device Application Interface (strict-safe, preserves document.title).
 */
const dai = function (profile, ida) {
  'use strict';

  var odf_func = {};
  var idf_func = {};
  var deregistered = false;

  var mac_addr = (function () {
    function s() {
      return Math.floor((1 + Math.random()) * 0x10000)
        .toString(16)
        .substring(1);
    }
    return s() + s() + s();
  })();

  if (profile.is_sim === undefined) profile.is_sim = false;
  if (profile.idf_list === undefined) profile.idf_list = [];
  if (profile.odf_list === undefined) profile.odf_list = [];

  profile.df_list = [];

  for (var i = 0; i < profile.odf_list.length; i++) {
    var odf_fn = profile.odf_list[i];
    var odf_name = typeof odf_fn === 'function' ? odf_fn.name : String(odf_fn);
    if (odf_name.length >= 2 && odf_name[odf_name.length - 2] === '_') {
      odf_name = odf_name.slice(0, -2) + '-' + odf_name.slice(-1);
    }
    odf_func[odf_name] = odf_fn;
    profile.odf_list[i] = odf_name;
    profile.df_list.push(odf_name);
  }

  for (var j = 0; j < profile.idf_list.length; j++) {
    var idf_fn = profile.idf_list[j];
    var idf_name = typeof idf_fn === 'function' ? idf_fn.name : String(idf_fn);
    if (idf_name.length >= 2 && idf_name[idf_name.length - 2] === '_') {
      idf_name = idf_name.slice(0, -2) + '-' + idf_name.slice(-1);
    }
    idf_func[idf_name] = idf_fn;
    profile.idf_list[j] = idf_name;
    profile.df_list.push(idf_name);
  }

  function push(name) {
    var fn = idf_func[name];
    if (typeof fn !== 'function') return;
    var data = fn();
    if (data !== undefined && data !== null && data !== '') {
      dan.push(name, data);
    }
  }

  function pull(name, data) {
    if (name === 'Control') {
      switch (data[0]) {
        case 'SET_DF_STATUS':
          dan.push('Control', ['SET_DF_STATUS_RSP', data[1]]);
          break;
        case 'RESUME':
          ida.suspended = false;
          dan.push('Control', ['RESUME_RSP', ['OK']]);
          break;
        case 'SUSPEND':
          ida.suspended = true;
          dan.push('Control', ['SUSPEND_RSP', ['OK']]);
          break;
      }
    } else if (typeof odf_func[name] === 'function') {
      odf_func[name](data);
    }
  }

  function init_callback(result) {
    if (typeof ida.ida_init === 'function') {
      ida.ida_init(result);
    }
  }

  function deregister() {
    if (deregistered) return;
    deregistered = true;
    dan.deregister();
  }

  window.addEventListener('pagehide', deregister);
  dan.init(push, pull, csmapi.get_endpoint(), mac_addr, profile, init_callback);

  return { deregister: deregister };
};
