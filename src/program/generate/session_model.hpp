#pragma once

#include "qwada/model/adapter.hpp"
#include "qwada/program/options.hpp"

namespace qwada::program::generate {

/// A model served through its sessions, to its exit code.
int run_session_model(qwada::program::CommonOptions& o, const qwada::model::ModelAdapter& adapter);

}  // namespace qwada::program::generate
