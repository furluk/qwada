// src/program/serve/session_engine.hpp - serving a model that offers only a ModelSession.
#pragma once

#include "request.hpp"
#include "qwada/model/adapter.hpp"

namespace qwada::program::serve {

/// Serves until QUIT or stdin closes; returns the process exit code.
int run_session(CommonOptions& o, qwada::core::ModelFile& file, const qwada::model::ModelAdapter& adapter,
                qwada::model::LoadedModel& model);

}  // namespace qwada::program::serve
