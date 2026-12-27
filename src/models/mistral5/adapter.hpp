#pragma once
#include "qwada/model/adapter.hpp"

namespace qwada::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}
