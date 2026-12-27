// qwada/program/grammar/tool_form.hpp - how a model writes a tool call and its thinking, for the grammars.
#pragma once

#include <string>

namespace qwada::program::grammar {

struct ToolForm {
    std::string call_open, call_close;
    std::string fn_open, fn_mid, fn_close;            ///< fn_open NAME fn_mid PARAMETERS fn_close
    std::string param_open, param_mid_text, param_mid_value, param_close;   ///< param_open NAME param_mid_* VALUE param_close
    std::string text_end;                             ///< what ends a parameter's free text
    bool calls_share_block = false;                   ///< several calls in one call_open .. call_close, joined by a newline
    std::string trigger;                              ///< the text that starts a call: the lazy trigger
    /// The arguments are one JSON object of the tool's parameter schema: fn_open NAME fn_mid ARGUMENTS fn_close, the
    /// param_* fields unused.
    bool json_args = false;
    std::string think_open = "<think>", think_close = "</think>";
    bool reply_opens_think = false;                   ///< the model writes think_open itself, first in its reply
};

/// The running model's form, set before the vocabulary is read; a tool grammar is refused until a model set it.
void set_tool_form(const ToolForm& form);
const ToolForm& tool_form();

}  // namespace qwada::program::grammar
