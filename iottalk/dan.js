/**
 * dan - IoTtalk Device Application to Network module (cleaned & strict-safe).
 */
var dan = (function () {
  'use strict';

  var RETRY_COUNT = 3;
  var RETRY_INTERVAL = 2000;
  var POLLING_INTERVAL = 500;

  var _pull = null;
  var _push = null;
  var _mac_addr = '';
  var _profile = {};
  var _registered = false;
  var _idf_list = [];
  var _odf_list = [];
  var _df_list = [];
  var _df_selected = {};
  var _odf_timestamp = {};
  var _suspended = false;
  var _ctl_timestamp = '';
  var _password = '';
  var _timer = null;

  function init(pushFn, pullFn, endpoint, mac_addr, profile, callback) {
    _pull = pullFn;
    _push = pushFn;
    _mac_addr = mac_addr;

    function init_callback(result) {
      if (callback) {
        callback(result ? csmapi.get_endpoint() : 'register failed');
      }
    }
    register(endpoint, profile, init_callback);
  }

  function register(endpoint, profile, callback) {
    _profile = profile;
    csmapi.set_endpoint(endpoint);

    var retry_count = 0;
    function register_callback(result, d_name, password) {
      if (result) {
        if (!_registered) {
          _registered = true;
          _password = password || '';
          profile.d_name = d_name || profile.d_name;
          _idf_list = profile.idf_list.slice();
          _odf_list = profile.odf_list.slice();
          _df_list = profile.df_list.slice();

          for (var i = 0; i < _df_list.length; i++) {
            _df_selected[_df_list[i]] = false;
          }
          for (var j = 0; j < _odf_list.length; j++) {
            _odf_timestamp[_odf_list[j]] = '';
          }
          _ctl_timestamp = '';
          _suspended = false;
          _timer = setTimeout(pull_ctl, 0);
        }
        if (callback) callback(true);
      } else if (retry_count < RETRY_COUNT - 1) {
        retry_count += 1;
        _timer = setTimeout(function () {
          csmapi.register(_mac_addr, profile, register_callback);
        }, RETRY_INTERVAL);
      } else if (callback) {
        callback(false);
      }
    }
    csmapi.register(_mac_addr, profile, register_callback);
  }

  function pull_ctl() {
    if (!_registered) return;

    function pull_ctl_callback(dataset) {
      if (!_registered) return;
      if (has_new_data(dataset, _ctl_timestamp)) {
        _ctl_timestamp = dataset[0][0];
        if (handle_command_message(dataset[0][1])) {
          _pull('Control', dataset[0][1]);
        } else {
          console.warn('[IoTtalk] Problematic command message:', dataset[0][1]);
        }
      }
      pull_odf(0);
    }

    csmapi.pull(_mac_addr, _password, '__Ctl_O__', pull_ctl_callback);
  }

  function pull_odf(index) {
    if (!_registered) return;

    if (_suspended || index >= _odf_list.length) {
      _timer = setTimeout(push_idf, POLLING_INTERVAL, 0);
      return;
    }

    var odf_name = _odf_list[index];
    if (!_df_selected[odf_name]) {
      pull_odf(index + 1);
      return;
    }

    function pull_odf_callback(dataset) {
      if (!_registered) return;
      if (has_new_data(dataset, _odf_timestamp[odf_name])) {
        _odf_timestamp[odf_name] = dataset[0][0];
        _pull(odf_name, dataset[0][1]);
      }
      _timer = setTimeout(pull_odf, POLLING_INTERVAL, index + 1);
    }

    csmapi.pull(_mac_addr, _password, odf_name, pull_odf_callback);
  }

  function push_idf(index) {
    if (!_registered) return;

    if (_suspended || index >= _idf_list.length) {
      _timer = setTimeout(pull_ctl, POLLING_INTERVAL);
      return;
    }

    var idf_name = _idf_list[index];
    if (!_df_selected[idf_name]) {
      push_idf(index + 1);
      return;
    }

    _push(idf_name);
    _timer = setTimeout(push_idf, POLLING_INTERVAL, index + 1);
  }

  function handle_command_message(data) {
    if (!Array.isArray(data) || data.length === 0) return false;
    switch (data[0]) {
      case 'RESUME':
        _suspended = false;
        break;
      case 'SUSPEND':
        _suspended = true;
        break;
      case 'SET_DF_STATUS': {
        var flags = data[1] && data[1].cmd_params && data[1].cmd_params[0];
        if (!flags || flags.length !== _df_list.length) {
          console.warn('[IoTtalk] DF status length mismatch:', flags, _df_list);
          return false;
        }
        for (var i = 0; i < _df_list.length; i++) {
          _df_selected[_df_list[i]] = flags[i] === '1';
        }
        break;
      }
      default:
        console.warn('[IoTtalk] Unknown command:', data);
        return false;
    }
    return true;
  }

  function has_new_data(dataset, timestamp) {
    return Array.isArray(dataset) && dataset.length > 0 && timestamp !== dataset[0][0];
  }

  function push(idf_name, data, callback) {
    var payload = Array.isArray(data) ? data : [data];
    var target = idf_name === 'Control' ? '__Ctl_I__' : idf_name;
    if (target === '__Ctl_I__' || _df_selected[target]) {
      csmapi.push(_mac_addr, _password, target, payload, callback);
    }
  }

  function deregister(callback) {
    if (_timer !== null) {
      clearTimeout(_timer);
      _timer = null;
    }
    if (!_registered) {
      if (callback) callback(true);
      return;
    }
    _registered = false;
    csmapi.deregister(_mac_addr, callback);
  }

  return {
    init: init,
    register: register,
    push: push,
    deregister: deregister,
    is_registered: function () {
      return _registered;
    },
  };
})();
