# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file cmake/NNTileOptions.cmake
# The build options of the tree: AUTO, or a value.
#
# @version 2.0.0

include_guard(GLOBAL)

# A one-value keyword of nntile_option given an empty value (a CHECK or a
# HINT that was not given) makes an empty variable, which the code below
# reads as none. Under the old rule of CMP0174 it is unset instead, and
# CMake 4.1 and newer warn at each.
if(POLICY CMP0174)
    cmake_policy(SET CMP0174 NEW)
endif()

# Every build option of the tree is one cache entry whose default is AUTO.
# A switch (BUILD_LIBNNTILE, NNTILE_ENABLE_CUDA, ...) is ON or OFF. A
# parameter (NNHAUL_ROOT, TORCH_NNTILE_WHEEL_VERSION, ...) is a value: a
# path, a version, a list.
#
#   AUTO  Deduced from the options resolved before it and from what the
#         machine has. A switch is ON when everything it needs is there
#         and OFF otherwise; a parameter takes what the tree finds for it.
#         The configure prints one line per option, and the line says which
#         and why: "NNTile option BUILD_TORCH_NNTILE: OFF (AUTO: needs ...)".
#   ON, a value
#         Built, used. A configure that cannot stops with a message that
#         names the option, what it needs or what is wrong with the value,
#         and how to mend it.
#   OFF   Not built, whatever the machine has. The options left at AUTO
#         that need it follow it to OFF, and their lines say so.
#
# What the device kind needs of the toolkit is no option's and is checked
# where this tree enables the CUDA language, after the lines: a toolkit of
# 12.0 or newer, and cuBLAS (a thin toolkit has nvcc and none; the pip
# nvidia-* packages give theirs, by the rule of
# cmake/NNTilePreferPipCuda.cmake). Either missing stops the configure,
# whatever turned NNTILE_ENABLE_CUDA on. The nnhaul directory, configured
# on its own, enables the language itself: the toolkit is its compiler's,
# and no version is asked of it; cuBLAS missing is said there as here, and
# the pip rule is read there too, once in a configure, with the CMake it
# is written for, 3.24 and newer.
#
# Nothing is ever forced over a value the user gave. A value that cannot
# be honoured is reported, never changed: -DBUILD_LIBTORCH_NNTILE=OFF is OFF.
# A remedy names who gives the value it would change (nntile_give): the
# enclosing project's is read before the cache entry, and no -D on the
# command line changes it.
#
# What an option needs is declared with it, as pairs of a condition and the
# words for the messages: REQUIRES <condition> <what it needs>. A condition
# reads the facts of the machine (set by the probes below) and the options
# resolved before it, so an option is declared after what it needs; the
# resolution refuses the other order. AUTO_IF <condition> <words> narrows
# what AUTO builds: the option is ON at AUTO only while the condition holds,
# and the words say why it is not.
#
# A parameter is declared with PARAMETER and says how AUTO deduces it:
# RESOLVE <code> is CMake code that sets the option's variable, with every
# option declared before it resolved; it may set _how to say, for the line,
# how the value was found (else AUTO <words> is printed). CHECK <code>
# looks at a value given, whatever it is, and at one AUTO found where it is
# not nothing: it sets _unfit to the reason the configure cannot use the
# value, and to nothing where it can. ONE_OF lists the values the parameter
# takes. A parameter given an empty value has nothing, and its code says
# whether nothing is a value of it: an empty prefix asks for no installed
# library, an empty NNHAUL_ROOT for no engine outside the tree (an older
# tree wrote both into every build directory), an empty pip path for no
# pip package; an empty chunk class size, library type, wheel version,
# wheel directory, Catch2 tag or architecture list is refused.
# nntile_option_from_environment declares the parameters that at AUTO are
# an environment variable's value.
#
# A parameter that names something installed (NNTILE_PREFIX,
# TORCH_NNTILE_PREFIX) is asked for where it is given or its environment
# variable names a value. What is then under it is linked, and the switch
# that would build the same thing in this tree is OFF at AUTO; the prefix
# is on CMAKE_PREFIX_PATH from the moment the installed one is looked for,
# so that what it depends on is found under it too. The engine's root
# (NNHAUL_ROOT) asked for is on CMAKE_PREFIX_PATH too, from before an
# installed libnntile is looked for: its package config finds the engine it
# depends on under it. The switch given ON,
# the thing is built in this tree all the same and no installed one is
# looked for: the prefix is then a hint for what else is installed under
# it. A value neither given nor in the environment is looked for where an
# installed one may be linked, and the line says what was found or why
# nothing was looked for. An installed bridge is looked for only where the
# wheel may link it, and is linked only over an installed library: it was
# built against the one beside it, and over a library built here the
# configure stops and names the three remedies.
#
# Not options of the tree: CMake's own variables (CMAKE_BUILD_TYPE,
# CMAKE_INSTALL_PREFIX, CMAKE_PREFIX_PATH, the compilers), the install
# directories (CMake's GNUInstallDirs', and NNHAUL_INSTALL_CMAKEDIR beside
# them), and the options of the code the tree takes with it, which the tree
# sets where it needs them: the fetched libraries' own, and the bundled
# coverage module's (cmake/CodeCoverage.cmake, included where a report is
# built). One switch of a fetched library is an option of the tree:
# nlohmann_json's install, JSON_Install, where the library is fetched
# (external/CMakeLists.txt), which the tree cannot honour OFF.
#
# An enclosing project gives an option its value with
# nntile_set_option(<name> <value>) before it adds the tree, or with a
# variable of the option's name left in scope, which is read as option()
# reads one (CMP0077). The option is then given, and no cache entry is
# made. (NNTile gives the embedded nnhaul its switches the first way.) A
# cache entry of the same name is then not read, and a warning says so
# where it says otherwise: one at AUTO is the default and agrees with
# whatever is given, and one of the same value is not told from it.

# _nntile_value_kind(<text> <out>)
#   AUTO, ON or OFF for a text in a spelling CMake's if() takes for true
#   or false, 1 and 0 among the numbers; "" for any other text (another
#   number among them: 2 is true to if(), and is refused here).
function(_nntile_value_kind _text _out)
    string(TOUPPER "${_text}" _upper)
    if(_upper STREQUAL "AUTO")
        set(_kind AUTO)
    elseif(_upper MATCHES "^(1|ON|YES|TRUE|Y)$")
        set(_kind ON)
    elseif(_upper MATCHES "^(0|OFF|NO|FALSE|N|IGNORE|NOTFOUND|)$"
            OR _upper MATCHES "-NOTFOUND$")
        set(_kind OFF)
    else()
        set(_kind "")
    endif()
    set(${_out} "${_kind}" PARENT_SCOPE)
endfunction()

# nntile_option(<name> <doc>
#     [PARAMETER [ONE_OF <value>...] [AUTO <words>] RESOLVE <code>
#      [CHECK <code>]]
#     [HINT <how to supply what it needs>] [AUTO_IF <condition> <words>]
#     [REQUIRES <condition> <what it needs>]...)
#   Declares the build option <name>: a switch without PARAMETER, a
#   parameter with it.
function(nntile_option _opt _doc)
    set(_flags "PARAMETER")
    set(_one "HINT;AUTO;RESOLVE;CHECK")
    set(_multi "AUTO_IF;REQUIRES;ONE_OF")
    cmake_parse_arguments(PARSE_ARGV 2 ARG "${_flags}" "${_one}" "${_multi}")
    if(ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "NNTile option ${_opt}: unknown arguments "
            "${ARG_UNPARSED_ARGUMENTS}")
    endif()
    get_property(_declared GLOBAL PROPERTY NNTILE_OPTIONS)
    if(_opt IN_LIST _declared)
        message(FATAL_ERROR "NNTile option ${_opt} is declared twice")
    endif()
    list(LENGTH ARG_AUTO_IF _n)
    if(NOT _n EQUAL 0 AND NOT _n EQUAL 2)
        message(FATAL_ERROR "NNTile option ${_opt}: AUTO_IF wants a "
            "condition and the words for when it does not hold")
    endif()
    list(LENGTH ARG_REQUIRES _n)
    math(EXPR _odd "${_n} % 2")
    if(NOT _odd EQUAL 0)
        message(FATAL_ERROR "NNTile option ${_opt}: REQUIRES wants a "
            "condition and a text per need")
    endif()
    if(ARG_PARAMETER)
        if("${ARG_RESOLVE}" STREQUAL "")
            message(FATAL_ERROR "NNTile option ${_opt}: a parameter wants "
                "RESOLVE <code>, the code that gives its value at AUTO")
        endif()
        if(ARG_AUTO_IF OR ARG_REQUIRES)
            message(FATAL_ERROR "NNTile option ${_opt}: a parameter takes "
                "neither AUTO_IF nor REQUIRES: its code reads what it needs")
        endif()
    elseif(NOT "${ARG_RESOLVE}" STREQUAL "" OR NOT "${ARG_CHECK}" STREQUAL ""
            OR NOT "${ARG_AUTO}" STREQUAL "" OR ARG_ONE_OF)
        message(FATAL_ERROR "NNTile option ${_opt}: AUTO, RESOLVE, CHECK "
            "and ONE_OF are of a parameter (PARAMETER)")
    endif()
    set_property(GLOBAL APPEND PROPERTY NNTILE_OPTIONS "${_opt}")
    set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_PARAMETER "${ARG_PARAMETER}")
    set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_AUTO_IF "${ARG_AUTO_IF}")
    set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_REQUIRES "${ARG_REQUIRES}")
    set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_HINT "${ARG_HINT}")
    set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_AUTO "${ARG_AUTO}")
    set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_RESOLVE "${ARG_RESOLVE}")
    set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_CHECK "${ARG_CHECK}")
    set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_ONE_OF "${ARG_ONE_OF}")

    # The value and where it came from: the enclosing project (a variable
    # it left in scope is read first, as option() reads one), the user (a
    # cache entry), or nobody (AUTO, and the cache entry is made). DEFINED
    # holds for a cache entry too, so the variable is unset in this scope
    # only, and what stays is the cache entry. (CACHE{x} in if() needs
    # CMake 3.21.)
    set(_source "")
    set(_value "")
    set(_seen FALSE)
    set(_seen_value "")
    if(DEFINED ${_opt})
        set(_seen TRUE)
        set(_seen_value "${${_opt}}")
    endif()
    unset(${_opt})
    set(_cache_set FALSE)
    if(DEFINED ${_opt})
        set(_cache_set TRUE)
        set(_cache "${${_opt}}")
    endif()
    # A variable seen that the cache entry does not account for. One of the
    # same text as the cache entry is not told from it: the value is the
    # same either way.
    set(_normal_set FALSE)
    if(_seen AND NOT _cache_set)
        set(_normal_set TRUE)
    elseif(_cache_set AND NOT "${_seen_value}" STREQUAL "${_cache}")
        set(_normal_set TRUE)
    endif()
    set(_normal "${_seen_value}")
    get_property(_supplied GLOBAL PROPERTY NNTILE_OPTION_${_opt}_SUPPLIED SET)
    if(_supplied OR _normal_set)
        set(_source " by the enclosing project")
        if(_supplied)
            get_property(_value GLOBAL PROPERTY NNTILE_OPTION_${_opt}_SUPPLIED)
        else()
            set(_value "${_normal}")
        endif()
    elseif(_cache_set)
        set(_value "${_cache}")
    else()
        set(${_opt} "AUTO" CACHE STRING "${_doc}")
        if(ARG_PARAMETER)
            set_property(CACHE ${_opt} PROPERTY STRINGS "AUTO;${ARG_ONE_OF}")
        else()
            set_property(CACHE ${_opt} PROPERTY STRINGS "AUTO;ON;OFF")
        endif()
        set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_GIVEN AUTO)
        set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_SOURCE "")
        return()
    endif()

    # What was given: AUTO; for a switch, ON or OFF in any spelling CMake
    # takes for true or false; for a parameter, its text.
    string(TOUPPER "${_value}" _upper)
    if(_upper STREQUAL "AUTO")
        set(_given AUTO)
    elseif(ARG_PARAMETER)
        set(_given "${_value}")
    else()
        _nntile_value_kind("${_value}" _given)
        if("${_given}" STREQUAL "")
            message(FATAL_ERROR "NNTile option ${_opt}='${_value}' is "
                "not one of AUTO, ON, OFF")
        endif()
    endif()
    # The entry is named where it says otherwise. One at AUTO is the
    # default and agrees with whatever is given. An older NNTile wrote
    # its own values into entries of the embedded nnhaul's switches, so a
    # build directory of that tree holds entries that agree.
    if(_cache_set AND NOT _source STREQUAL "")
        string(TOUPPER "${_cache}" _cache_upper)
        set(_cache_agrees FALSE)
        if(_cache_upper STREQUAL "AUTO")
            set(_cache_agrees TRUE)
        elseif(ARG_PARAMETER)
            if("${_cache}" STREQUAL "${_value}")
                set(_cache_agrees TRUE)
            endif()
        else()
            _nntile_value_kind("${_cache}" _cache_kind)
            if(_cache_kind STREQUAL "${_given}")
                set(_cache_agrees TRUE)
            endif()
        endif()
        if(NOT _cache_agrees)
            message(WARNING "NNTile option ${_opt}: the enclosing project "
                "gives it the value ${_opt}=${_value}; the cache entry "
                "${_opt}='${_cache}' is not read")
        endif()
    endif()
    if(_cache_set AND _source STREQUAL "")
        # The type is the option's, so cmake-gui offers the values.
        set_property(CACHE ${_opt} PROPERTY TYPE STRING)
        if(ARG_PARAMETER)
            set_property(CACHE ${_opt} PROPERTY STRINGS "AUTO;${ARG_ONE_OF}")
        else()
            set_property(CACHE ${_opt} PROPERTY STRINGS "AUTO;ON;OFF")
        endif()
        set_property(CACHE ${_opt} PROPERTY HELPSTRING "${_doc}")
    endif()
    set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_GIVEN "${_given}")
    set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_SOURCE "${_source}")
endfunction()

# nntile_set_option(<name> <value>)
#   The enclosing project's value of the build option <name>, for a tree
#   about to be added. Also the plain variable, for the project's own use.
function(nntile_set_option _opt _value)
    set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_SUPPLIED "${_value}")
    set(${_opt} "${_value}" PARENT_SCOPE)
endfunction()

# nntile_value_given(<name> <out> <how>)
#   The value given for the option <name> before it is declared, read as
#   nntile_option reads one: the enclosing project's (nntile_set_option),
#   then a variable of the name in scope that the cache entry does not
#   account for, then the cache entry. <how> is nntile_set_option,
#   variable, cache, or "" where nothing is given. (The tree reads two
#   names this way that it refuses before their directory is added,
#   cmake/NNTileBackends.cmake.)
function(nntile_value_given _opt _out _how)
    set(_value "")
    set(_source "")
    get_property(_supplied GLOBAL PROPERTY NNTILE_OPTION_${_opt}_SUPPLIED SET)
    if(_supplied)
        get_property(_value GLOBAL PROPERTY NNTILE_OPTION_${_opt}_SUPPLIED)
        set(_source "nntile_set_option")
    else()
        # DEFINED holds for a cache entry too: the variable is unset in
        # this scope only, and what stays is the cache entry.
        set(_seen FALSE)
        set(_seen_value "")
        if(DEFINED ${_opt})
            set(_seen TRUE)
            set(_seen_value "${${_opt}}")
        endif()
        unset(${_opt})
        set(_cache_set FALSE)
        set(_cache "")
        if(DEFINED ${_opt})
            set(_cache_set TRUE)
            set(_cache "${${_opt}}")
        endif()
        if(_seen AND (NOT _cache_set
                OR NOT "${_seen_value}" STREQUAL "${_cache}"))
            set(_value "${_seen_value}")
            set(_source "variable")
        elseif(_cache_set)
            set(_value "${_cache}")
            set(_source "cache")
        endif()
    endif()
    set(${_out} "${_value}" PARENT_SCOPE)
    set(${_how} "${_source}" PARENT_SCOPE)
endfunction()

# nntile_option_given(<name> <out>)
#   The value the option was given: AUTO, ON, OFF, or a parameter's text.
function(nntile_option_given _opt _out)
    get_property(_set GLOBAL PROPERTY NNTILE_OPTION_${_opt}_GIVEN SET)
    if(NOT _set)
        message(FATAL_ERROR "NNTile option ${_opt} is not declared")
    endif()
    get_property(_given GLOBAL PROPERTY NNTILE_OPTION_${_opt}_GIVEN)
    set(${_out} "${_given}" PARENT_SCOPE)
endfunction()

# nntile_by_enclosing(<name> <out>)
#   TRUE where the enclosing project gives the option <name>'s value (a
#   variable it left in scope, or nntile_set_option), which is read before
#   the cache entry and which no -D on the command line changes.
function(nntile_by_enclosing _opt _out)
    get_property(_source GLOBAL PROPERTY NNTILE_OPTION_${_opt}_SOURCE)
    if("${_source}" STREQUAL "")
        set(${_out} FALSE PARENT_SCOPE)
    else()
        set(${_out} TRUE PARENT_SCOPE)
    endif()
endfunction()

# nntile_give(<name> <value> <out> [FIRST])
#   The words by which a remedy says to give the option <name> the value
#   <value>: with -D on the command line, or by the enclosing project where
#   it gives the option's value (nntile_by_enclosing). FIRST: as the first
#   words of a sentence, the first letter a capital.
function(nntile_give _opt _value _out)
    nntile_by_enclosing("${_opt}" _enclosing)
    if(_enclosing)
        set(_words "have the enclosing project give ${_opt}=${_value}")
    else()
        set(_words "pass -D${_opt}=${_value}")
    endif()
    if(ARGC GREATER 3)
        string(SUBSTRING "${_words}" 0 1 _first)
        string(TOUPPER "${_first}" _first)
        string(SUBSTRING "${_words}" 1 -1 _rest)
        set(_words "${_first}${_rest}")
    endif()
    set(${_out} "${_words}" PARENT_SCOPE)
endfunction()

# nntile_option_asked(<name> <out-asked> [<out-value>])
#   TRUE where the parameter <name> is asked for: given, or named by its
#   environment variable where it is at AUTO. FALSE where neither says
#   anything, and what the parameter names is looked for. Where a third
#   argument is given, it is the value asked for: the one given, else the
#   environment's; empty where none is.
function(nntile_option_asked _opt _out)
    nntile_option_given("${_opt}" _given)
    # Nothing given is not asked for: an empty value is a value of none.
    set(_asked FALSE)
    set(_asked_value "")
    if(NOT "${_given}" STREQUAL "AUTO" AND NOT "${_given}" STREQUAL "")
        set(_asked TRUE)
        set(_asked_value "${_given}")
    elseif("${_given}" STREQUAL "AUTO"
            AND DEFINED ENV{${_opt}} AND NOT "$ENV{${_opt}}" STREQUAL "")
        set(_asked TRUE)
        set(_asked_value "$ENV{${_opt}}")
    endif()
    set(${_out} "${_asked}" PARENT_SCOPE)
    if(ARGC GREATER 2)
        set("${ARGV2}" "${_asked_value}" PARENT_SCOPE)
    endif()
endfunction()

# nntile_option_from_environment(<name> <doc> [NONE <words>] [CHECK <code>]
#                                [HINT <text>])
#   Declares the parameter <name>: at AUTO the environment variable of the
#   same name where it is set and not empty, else nothing. A variable set
#   and empty is nothing too, and its line says that it is empty in the
#   environment, where NONE's words say it is not in it.
function(nntile_option_from_environment _opt _doc)
    cmake_parse_arguments(ARG "" "NONE;CHECK;HINT" "" ${ARGN})
    if("${ARG_NONE}" STREQUAL "")
        set(ARG_NONE "not in the environment")
    endif()
    set(_resolve [==[
        if(DEFINED ENV{@NAME@} AND NOT "$ENV{@NAME@}" STREQUAL "")
            set(@NAME@ "$ENV{@NAME@}")
            set(_how "AUTO: the environment's")
        else()
            set(@NAME@ "")
            set(_how "AUTO: @NONE@")
            if(DEFINED ENV{@NAME@})
                string(REPLACE "not in the environment"
                    "empty in the environment" _how "${_how}")
            endif()
        endif()
    ]==])
    string(REPLACE "@NAME@" "${_opt}" _resolve "${_resolve}")
    string(REPLACE "@NONE@" "${ARG_NONE}" _resolve "${_resolve}")
    nntile_option(${_opt} "${_doc}" PARAMETER
        RESOLVE "${_resolve}" CHECK "${ARG_CHECK}" HINT "${ARG_HINT}")
endfunction()

# _nntile_reads_unresolved(<text> <option> <resolved-list>)
#   Fails when the text names an option that is declared but is not in the
#   list of the resolved ones: an option reads what comes before it.
function(_nntile_reads_unresolved _text _opt _done)
    get_property(_all GLOBAL PROPERTY NNTILE_OPTIONS)
    foreach(_other IN LISTS _all)
        if(NOT _other STREQUAL _opt AND NOT _other IN_LIST _done
                AND _text MATCHES "(^|[^A-Za-z0-9_])${_other}([^A-Za-z0-9_]|$)")
            message(FATAL_ERROR "NNTile option ${_opt} reads ${_other} "
                "before it is resolved: declare an option after the options "
                "it reads")
        endif()
    endforeach()
endfunction()

# nntile_resolve_options([<name>...])
#   Resolves, in declaration order, every declared option that is not yet
#   resolved, into a plain variable of its name: ON or OFF for a switch, a
#   value for a parameter. With names, only those, in the order given (a
#   parameter before the switches that read what was found under its
#   value, so that its refusal of a value comes first). Prints one line per
#   option. A switch given ON that cannot be built, a parameter given a
#   value the configure cannot use, and a parameter that at AUTO took one it
#   cannot, stop the configure. Code and a condition
#   are evaluated as code, here and not through a helper: an if() over an
#   expanded text does not read as the text it stands for, and a function
#   does not see what it sets in its parent's scope until it returns, so an
#   option resolved in this call is kept here as well.
function(nntile_resolve_options)
    get_property(_all GLOBAL PROPERTY NNTILE_OPTIONS)
    get_property(_done GLOBAL PROPERTY NNTILE_OPTIONS_RESOLVED)
    if(ARGC)
        foreach(_opt IN LISTS ARGN)
            if(NOT _opt IN_LIST _all)
                message(FATAL_ERROR "NNTile option ${_opt} is not declared")
            endif()
        endforeach()
        set(_todo "${ARGN}")
    else()
        set(_todo "${_all}")
    endif()
    foreach(_opt IN LISTS _todo)
        if(_opt IN_LIST _done)
            continue()
        endif()
        get_property(_given GLOBAL PROPERTY NNTILE_OPTION_${_opt}_GIVEN)
        get_property(_source GLOBAL PROPERTY NNTILE_OPTION_${_opt}_SOURCE)
        get_property(_hint GLOBAL PROPERTY NNTILE_OPTION_${_opt}_HINT)
        get_property(_parameter GLOBAL PROPERTY NNTILE_OPTION_${_opt}_PARAMETER)
        if(_parameter)
            get_property(_resolve GLOBAL PROPERTY NNTILE_OPTION_${_opt}_RESOLVE)
            get_property(_check GLOBAL PROPERTY NNTILE_OPTION_${_opt}_CHECK)
            get_property(_one_of GLOBAL PROPERTY NNTILE_OPTION_${_opt}_ONE_OF)
            get_property(_auto_words GLOBAL PROPERTY NNTILE_OPTION_${_opt}_AUTO)
            _nntile_reads_unresolved("${_resolve}" "${_opt}" "${_done}")
            _nntile_reads_unresolved("${_check}" "${_opt}" "${_done}")
            set(_how "")
            set(_unfit "")
            if("${_given}" STREQUAL "AUTO")
                set(${_opt} "")
                cmake_language(EVAL CODE "${_resolve}")
                set(_value "${${_opt}}")
                if("${_how}" STREQUAL "")
                    if("${_auto_words}" STREQUAL "")
                        set(_how "AUTO")
                    else()
                        set(_how "AUTO: ${_auto_words}")
                    endif()
                endif()
                # A value AUTO found is examined like one given, where it
                # is not nothing: nothing is what the switches report.
                if(NOT "${_value}" STREQUAL "" AND NOT "${_check}" STREQUAL "")
                    cmake_language(EVAL CODE "${_check}")
                endif()
                if(NOT "${_unfit}" STREQUAL "")
                    set(_message "")
                    string(APPEND _message "NNTile option ${_opt} is "
                        "'${_value}' (${_how}) and cannot be used: ${_unfit}.")
                    if(NOT _hint STREQUAL "")
                        string(APPEND _message "\n  ${_hint}")
                    endif()
                    message(FATAL_ERROR "${_message}")
                endif()
            else()
                if(_one_of AND NOT "${_given}" IN_LIST _one_of)
                    list(JOIN _one_of ", " _allowed)
                    message(FATAL_ERROR "NNTile option ${_opt}='${_given}' "
                        "is not one of AUTO, ${_allowed}")
                endif()
                set(${_opt} "${_given}")
                # Nothing given is examined like any value: the code says
                # whether nothing is one (a prefix takes it, a chunk class
                # size does not).
                if(NOT "${_check}" STREQUAL "")
                    cmake_language(EVAL CODE "${_check}")
                endif()
                if(NOT "${_unfit}" STREQUAL "")
                    set(_message "")
                    string(APPEND _message "NNTile option ${_opt} is given as "
                        "'${_given}' and cannot be used: ${_unfit}.")
                    if(NOT _hint STREQUAL "")
                        string(APPEND _message "\n  ${_hint}")
                    endif()
                    if(NOT _source STREQUAL "")
                        string(APPEND _message "\n  ${_opt} is given by the "
                            "enclosing project, and no -D on the command line "
                            "changes it: have the enclosing project give it "
                            "another value, or AUTO.")
                    endif()
                    message(FATAL_ERROR "${_message}")
                endif()
                set(_value "${_given}")
                set(_how "given")
            endif()
        else()
            get_property(_auto_if GLOBAL PROPERTY NNTILE_OPTION_${_opt}_AUTO_IF)
            get_property(_reqs GLOBAL PROPERTY NNTILE_OPTION_${_opt}_REQUIRES)
            set(_missing "")
            set(_needed_options "")
            # The words of AUTO_IF, when its condition does not hold. They are
            # no need of a value given ON: they only say what AUTO builds.
            set(_auto_off "")
            if(_auto_if)
                list(GET _auto_if 0 _cond)
                _nntile_reads_unresolved("${_cond}" "${_opt}" "${_done}")
                set(_holds FALSE)
                cmake_language(EVAL CODE
                    "if(${_cond})\n  set(_holds TRUE)\nendif()")
                if(NOT _holds)
                    list(GET _auto_if 1 _auto_off)
                endif()
            endif()
            while(_reqs)
                list(POP_FRONT _reqs _cond _text)
                _nntile_reads_unresolved("${_cond}" "${_opt}" "${_done}")
                set(_holds FALSE)
                cmake_language(EVAL CODE
                    "if(${_cond})\n  set(_holds TRUE)\nendif()")
                if(NOT _holds)
                    list(APPEND _missing "${_text}")
                    foreach(_other IN LISTS _done)
                        get_property(_other_value GLOBAL
                            PROPERTY NNTILE_OPTION_${_other}_VALUE)
                        if(_cond MATCHES "(^|[^A-Za-z0-9_])${_other}([^A-Za-z0-9_]|$)"
                                AND NOT _other_value)
                            list(APPEND _needed_options "${_other}")
                        endif()
                    endforeach()
                endif()
            endwhile()
            list(REMOVE_DUPLICATES _needed_options)

            if("${_given}" STREQUAL "ON" AND _missing)
                set(_lines "")
                foreach(_text IN LISTS _missing)
                    list(APPEND _lines "  ${_opt} needs ${_text}.")
                endforeach()
                if(_needed_options)
                    list(APPEND _lines "  An option it needs is OFF:")
                    foreach(_other IN LISTS _needed_options)
                        get_property(_how GLOBAL PROPERTY NNTILE_OPTION_${_other}_HOW)
                        get_property(_value GLOBAL PROPERTY NNTILE_OPTION_${_other}_VALUE)
                        get_property(_other_source GLOBAL PROPERTY
                            NNTILE_OPTION_${_other}_SOURCE)
                        list(APPEND _lines
                            "    ${_other}: ${_value} "
                            "(${_how}${_other_source})")
                    endforeach()
                endif()
                # A remedy that names -D mends nothing where the enclosing
                # project gives the value: said after the hint, of the
                # option and of each it needs that is OFF there.
                if(NOT _hint STREQUAL "")
                    list(APPEND _lines "  ${_hint}")
                endif()
                if(NOT _source STREQUAL "")
                    list(APPEND _lines "  ${_opt} is given by the enclosing "
                        "project, and no -D on the command line changes it: "
                        "have the enclosing project give ${_opt} OFF or AUTO.")
                endif()
                foreach(_other IN LISTS _needed_options)
                    get_property(_other_source GLOBAL PROPERTY
                        NNTILE_OPTION_${_other}_SOURCE)
                    if(NOT _other_source STREQUAL "")
                        list(APPEND _lines
                            "  ${_other} is given by the enclosing "
                            "project, and no -D on the command line changes "
                            "it: have the enclosing project give it ON.")
                    endif()
                endforeach()
                list(JOIN _lines "\n" _message)
                message(FATAL_ERROR "NNTile option ${_opt} is ON and cannot be "
                    "built: the configuration is incomplete.\n${_message}")
            endif()

            if(NOT "${_given}" STREQUAL "AUTO")
                set(_value "${_given}")
                set(_how "given")
            else()
                set(_why "${_auto_off}")
                if(_missing)
                    list(JOIN _missing "; " _needs)
                    if(NOT _why STREQUAL "")
                        set(_why "${_why}; ")
                    endif()
                    set(_why "${_why}needs ${_needs}")
                endif()
                if(NOT _why STREQUAL "")
                    set(_value OFF)
                    set(_how "AUTO: ${_why}")
                else()
                    set(_value ON)
                    set(_how "AUTO")
                endif()
            endif()
        endif()
        set(${_opt} "${_value}")
        set(${_opt} "${_value}" PARENT_SCOPE)
        list(APPEND _done "${_opt}")
        set_property(GLOBAL APPEND PROPERTY NNTILE_OPTIONS_RESOLVED "${_opt}")
        set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_VALUE "${_value}")
        set_property(GLOBAL PROPERTY NNTILE_OPTION_${_opt}_HOW "${_how}")
        if("${_value}" STREQUAL "")
            # Nothing, said so: an empty value would print as no value.
            set(_shown "\"\"")
        else()
            set(_shown "${_value}")
        endif()
        message(STATUS "NNTile option ${_opt}: ${_shown} (${_how}${_source})")
    endforeach()
endfunction()

# ---- the probes ------------------------------------------------------------
# The facts of the machine. The configure below calls each only while an
# option that reads its fact can still be built, so a configure that asks
# for no torch product never looks for LibTorch. cmake/tests/options
# replaces them with facts of its own.

# nntile_FOUND, nntile_DIR and NNTILE_BUILT_WITH_CUDA: an installed nntile
# package config. Where NNTILE_PREFIX names one (given, or the
# environment's), it is looked for under that one and nowhere else,
# whatever an earlier configure found.
macro(nntile_probe_installed_nntile)
    set(_prefix "${NNTILE_PREFIX}")
    if("${_prefix}" STREQUAL "AUTO")
        set(_prefix "$ENV{NNTILE_PREFIX}")
    endif()
    if(NOT "${_prefix}" STREQUAL "")
        string(FIND "${nntile_DIR}" "${_prefix}/" _under)
        if(NOT _under EQUAL 0)
            unset(nntile_DIR CACHE)
        endif()
        find_package(nntile QUIET CONFIG HINTS "${_prefix}" PATHS "${_prefix}"
            NO_DEFAULT_PATH)
    else()
        find_package(nntile QUIET CONFIG)
    endif()
endmacro()

# NNTILE_CUDA_COMPILER: the CUDA compiler, or empty. CMake's own check;
# the language is not enabled here.
macro(nntile_probe_cuda_compiler)
    include(CheckLanguage)
    check_language(CUDA)
    set(NNTILE_CUDA_COMPILER "${CMAKE_CUDA_COMPILER}")
endmacro()

# nntile_cuda_architectures(<list> <words>)
#   Declares and resolves the option CMAKE_CUDA_ARCHITECTURES, for a
#   configure that enables the CUDA language itself: called before the
#   language is enabled, so that CMake takes no list of its own. At AUTO
#   the list given here, and the words say what it is for the line. A
#   macro: the list is set in the scope that enables the language.
macro(nntile_cuda_architectures _architectures _words)
    set(_nntile_arch_resolve [==[set(CMAKE_CUDA_ARCHITECTURES "@ARCHITECTURES@")]==])
    string(REPLACE "@ARCHITECTURES@" "${_architectures}" _nntile_arch_resolve
        "${_nntile_arch_resolve}")
    nntile_option(CMAKE_CUDA_ARCHITECTURES
        "CUDA architectures the device kind and the CUDA kernels are built for: a semicolon-separated list of SM versions"
        PARAMETER
        AUTO "${_words}"
        RESOLVE "${_nntile_arch_resolve}"
        CHECK [==[
            if(CMAKE_CUDA_ARCHITECTURES STREQUAL "")
                set(_unfit "it is no architecture list")
            endif()
        ]==]
        HINT "Pass -DCMAKE_CUDA_ARCHITECTURES=<list>, or -DCMAKE_CUDA_ARCHITECTURES=AUTO for the default.")
    nntile_resolve_options()
    unset(_nntile_arch_resolve)
endmacro()

# Enables the CUDA language for the tree and finds the toolkit. The
# architecture list is an option, resolved before the language is enabled,
# so CMake takes none of its own.
macro(nntile_enable_cuda_language)
    nntile_cuda_architectures("70;75;80;86;89;90" "the list the tree builds for")
    enable_language(CUDA)
    find_package(CUDAToolkit 12.0 REQUIRED)
    # Prefer pip nvidia-*-cu12 for cublas/cudart when wheel CI (or a
    # local build) exports NVIDIA_* paths / NNTILE_CUDA_FROM_PIP.
    include("${PROJECT_SOURCE_DIR}/cmake/NNTilePreferPipCuda.cmake")
    # The kind links cuBLAS: a thin toolkit (nvcc and stubs) has none, and
    # the pip packages give theirs only where their paths are set. The
    # remedy names who gives the kind's value it would change (nntile_give).
    if(NOT TARGET CUDA::cublas)
        nntile_give(NNTILE_ENABLE_CUDA OFF _give_no_kind FIRST)
        message(FATAL_ERROR
            "The CUDA device kind needs cuBLAS, and none was found: neither "
            "the toolkit's (CUDAToolkit) nor the pip nvidia-* packages' "
            "(NVIDIA_CUBLAS_LIBRARY_PATH; torch_nntile/tools/"
            "setup_torch_cuda_env.sh sets it). ${_give_no_kind} for a build "
            "without the kind.")
    endif()
    # Shared cudart for every consumer of libnntile: the nnhaul branch
    # already pulls CUDA::cudart (shared) via the imported nnhaul target,
    # while the NNHaul-only path silently took nvcc's static default - two
    # different cudart instances across wheels of the same library, and a
    # baked-in launch path that no interposition or profiler can see. Set
    # before the NNHaul targets are created: a target-free variable is
    # captured at creation.
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endmacro()

# Torch_FOUND.
macro(nntile_probe_torch)
    find_package(Torch QUIET)
endmacro()

# torch_nntile_FOUND: an installed libtorch_nntile package. Where
# TORCH_NNTILE_PREFIX names one, as for nntile above, it is looked for under
# that one and nowhere else; with none, NNTILE_PREFIX is a hint.
macro(nntile_probe_installed_torch_nntile)
    set(_prefix "${TORCH_NNTILE_PREFIX}")
    if("${_prefix}" STREQUAL "AUTO")
        set(_prefix "$ENV{TORCH_NNTILE_PREFIX}")
    endif()
    if(NOT "${_prefix}" STREQUAL "")
        string(FIND "${torch_nntile_DIR}" "${_prefix}/" _under)
        if(NOT _under EQUAL 0)
            unset(torch_nntile_DIR CACHE)
        endif()
        find_package(torch_nntile QUIET CONFIG HINTS "${_prefix}" PATHS "${_prefix}"
            NO_DEFAULT_PATH)
    else()
        find_package(torch_nntile QUIET CONFIG HINTS "${NNTILE_PREFIX}")
    endif()
endmacro()

# Python3_Interpreter_FOUND.
macro(nntile_probe_python)
    find_package(Python3 COMPONENTS Interpreter QUIET)
endmacro()

# _nntile_prefix_on_path(<prefix>)
#   A prefix asked for is on CMAKE_PREFIX_PATH from here on: the packages
#   found under it find their own dependencies there too (the installed
#   nntile package does find_dependency(nnhaul)).
macro(_nntile_prefix_on_path _prefix)
    if(NOT "${_prefix}" STREQUAL "")
        list(APPEND CMAKE_PREFIX_PATH "${_prefix}")
    endif()
endmacro()

# ---- the configure ---------------------------------------------------------
# nntile_configure_options()
#   Declares and resolves the NNTile tree's options, in three rounds, so that
#   the CUDA language is enabled before LibTorch is looked for (a LibTorch
#   built with CUDA expects it), as the tree always did:
#     1. what needs no toolkit: where the engine comes from, where an
#        installed libnntile comes from, the library, and the tests;
#     2. the CUDA device kind: the installed libnntile's choice, the
#        architecture list, then the CUDA compiler;
#     3. the torch products, and where an installed libtorch_nntile comes
#        from.
#   Leaves every option resolved in the caller's scope.
macro(nntile_configure_options)
    # Where the engine comes from: a build directory or an install prefix
    # of nnhaul, or empty for the in-tree nnhaul/ (cmake/NNTileBackends.cmake
    # takes it from there). At AUTO it is the environment's NNHAUL_ROOT
    # where it is set, else empty; a value given wins over the environment.
    # An entry an older tree wrote is read as given: the empty one is its
    # default, the in-tree engine, and -DNNHAUL_ROOT=AUTO follows the
    # environment again. The entry through which that tree tracked the
    # environment goes. Resolved by name: a resolve of all would resolve
    # what an enclosing project declared before the configure, ahead of
    # the options its code reads.
    unset(NNHAUL_ROOT_ENV_SEEN CACHE)
    nntile_option_from_environment(NNHAUL_ROOT
        "Where the engine comes from: a build directory or an install prefix of nnhaul; empty = the in-tree nnhaul/"
        NONE "not in the environment: the in-tree engine"
        CHECK [==[
        if(NOT NNHAUL_ROOT STREQUAL "" AND NOT EXISTS "${NNHAUL_ROOT}")
            set(_unfit "there is no such directory")
        endif()
    ]==]
        HINT "Point NNHAUL_ROOT, on the command line or in the environment, at the directory nnhaul was built or installed in, or unset it for the in-tree engine.")
    nntile_resolve_options(NNHAUL_ROOT)
    # First of the options, and the root asked for is on CMAKE_PREFIX_PATH
    # from here on, as a prefix asked for is below, before an installed
    # libnntile is looked for: its package config finds the engine it
    # depends on under it (find_dependency(nnhaul)), whatever CMake makes
    # of the name (CMP0144).
    nntile_option_asked(NNHAUL_ROOT NNHAUL_ROOT_ASKED NNHAUL_ROOT_ASKED_VALUE)
    if(NNHAUL_ROOT_ASKED)
        _nntile_prefix_on_path("${NNHAUL_ROOT_ASKED_VALUE}")
    endif()

    # An installed libnntile, where one is linked instead of the one this
    # tree builds: where it comes from is an option. A prefix asked for is
    # what is linked, and at AUTO the library is not built here.
    nntile_option(NNTILE_PREFIX
        "An installed libnntile, by the prefix it was installed to: linked instead of the one this tree builds"
        PARAMETER
        AUTO "the prefix of the installed libnntile that was found"
        RESOLVE [==[
            if(DEFINED ENV{NNTILE_PREFIX} AND NOT "$ENV{NNTILE_PREFIX}" STREQUAL "")
                set(NNTILE_PREFIX "$ENV{NNTILE_PREFIX}")
                set(_how "AUTO: the environment's")
            elseif(NNTILE_PREFIX_PROBED AND nntile_DIR)
                # Only what this configure looked for found: nntile_DIR left
                # in the cache by an earlier configure, which linked an
                # installed library, is not one now.
                get_filename_component(NNTILE_PREFIX "${nntile_DIR}/../../.." ABSOLUTE)
            else()
                set(NNTILE_PREFIX "")
                set(_how "AUTO: none: ${NNTILE_PREFIX_NONE}")
            endif()
        ]==]
        CHECK [==[
            # Only where one was looked for under it (NNTILE_PREFIX_PROBED,
            # set by the configure): the library built in this tree, none
            # is. A config that is there and stopped at a dependency it did
            # not find (find_dependency) says so in its own words. A prefix
            # given empty is none: the library is looked for wherever then,
            # and a switch that needs what was not found says so itself.
            if(NOT "${NNTILE_PREFIX}" STREQUAL ""
                    AND NNTILE_PREFIX_PROBED AND NOT nntile_FOUND)
                if(nntile_DIR AND nntile_NOT_FOUND_MESSAGE)
                    set(_unfit "its package configuration stopped: ${nntile_NOT_FOUND_MESSAGE}")
                else()
                    set(_unfit "no nntile package config (nntileConfig.cmake) is under it")
                endif()
            endif()
        ]==]
        HINT "Pass the prefix libnntile was installed to, or -DNNTILE_PREFIX=AUTO.")
    nntile_option_asked(NNTILE_PREFIX NNTILE_PREFIX_ASKED
        NNTILE_PREFIX_ASKED_VALUE)
    nntile_option(BUILD_SHARED_LIBS
        "Build the libraries shared: the tree has no static build")
    nntile_option(BUILD_LIBNNTILE
        "Build the core C++ libnntile library"
        AUTO_IF "NOT NNTILE_PREFIX_ASKED"
            "an installed libnntile is linked instead (NNTILE_PREFIX)")
    nntile_option(BUILD_TESTING
        "Build the test trees of the components that are built"
        REQUIRES "BUILD_LIBNNTILE OR nntile_FOUND"
            "a libnntile to test: built in this tree (BUILD_LIBNNTILE) or installed (NNTILE_PREFIX or CMAKE_PREFIX_PATH)")
    nntile_option(BUILD_COVERAGE
        "Generate a code coverage report (the test trees are run to measure it)"
        AUTO_IF 0 "built only when it is asked for (-DBUILD_COVERAGE=ON)"
        HINT "Coverage is measured by running the tests: leave BUILD_TESTING at AUTO, or pass -DBUILD_TESTING=ON."
        REQUIRES BUILD_TESTING
            "the test trees (BUILD_TESTING): the report is measured by running them")
    nntile_option_given(BUILD_LIBNNTILE _given_lib)
    # A prefix asked for is on CMAKE_PREFIX_PATH before the installed
    # library is looked for: its package config finds what it depends on
    # under the prefix (find_dependency), and so does anything else.
    if(NNTILE_PREFIX_ASKED)
        _nntile_prefix_on_path("${NNTILE_PREFIX_ASKED_VALUE}")
    endif()
    # The installed library is looked for where one may be linked: under a
    # prefix asked for, and anywhere the library is not built here. Not
    # where the library is built here, a prefix asked for or not: its
    # package config would import the targets this tree builds, and the
    # prefix is then a hint for what else is installed under it.
    set(NNTILE_PREFIX_PROBED FALSE)
    set(NNTILE_PREFIX_NONE "libnntile is built in this tree")
    if(NOT _given_lib STREQUAL "ON"
            AND (NNTILE_PREFIX_ASKED OR _given_lib STREQUAL "OFF"))
        nntile_probe_installed_nntile()
        set(NNTILE_PREFIX_PROBED TRUE)
        set(NNTILE_PREFIX_NONE "no installed libnntile was found")
    endif()
    # Resolved first: its refusal of a prefix that holds no libnntile comes
    # before the switches' lines that read what was found.
    nntile_resolve_options(NNTILE_PREFIX)
    nntile_resolve_options()
    # OFF is given and cannot be honoured: libnntile's object libraries
    # are exported only through the shared build, and a static archive
    # would need them installed as objects. The remedy names who gives the
    # value (nntile_give).
    if(NOT BUILD_SHARED_LIBS)
        nntile_give(BUILD_SHARED_LIBS ON _give_shared FIRST)
        message(FATAL_ERROR
            "NNTile option BUILD_SHARED_LIBS=OFF cannot be honoured: static "
            "libnntile is not supported. The object libraries that make up "
            "nntile are not part of the install export. ${_give_shared} to "
            "build with shared libraries.")
    endif()
    # Reads BUILD_TESTING as a boolean, which it is from here on.
    include(CTest)

    nntile_option(NNTILE_ENABLE_CUDA
        "Build the CUDA device kind and the CUDA kernels (needs a CUDA toolkit)"
        HINT "Put a CUDA toolkit on the PATH, or pass -DCMAKE_CUDA_COMPILER=<path to nvcc>. For a build without the device kind use the core preset, cmake --preset core, or pass -DNNTILE_ENABLE_CUDA=OFF."
        REQUIRES NNTILE_CUDA_COMPILER "a CUDA compiler (nvcc)"
        REQUIRES "NOT DEFINED NNTILE_BUILT_WITH_CUDA OR NNTILE_BUILT_WITH_CUDA"
            "an installed libnntile built with CUDA: this build links the one under NNTILE_PREFIX, and the tree's CUDA kernels are useless over a library that has no CUDA kind")
    nntile_option_given(NNTILE_ENABLE_CUDA _given_cuda)
    if(NOT _given_cuda STREQUAL "OFF")
        nntile_probe_cuda_compiler()
    endif()
    nntile_resolve_options()
    if(NNTILE_ENABLE_CUDA)
        nntile_enable_cuda_language()
    endif()

    # An installed libtorch_nntile, as NNTILE_PREFIX above.
    nntile_option(TORCH_NNTILE_PREFIX
        "An installed libtorch_nntile, by the prefix it was installed to: linked instead of the one this tree builds"
        PARAMETER
        AUTO "the prefix of the installed libtorch_nntile that was found"
        RESOLVE [==[
            if(DEFINED ENV{TORCH_NNTILE_PREFIX} AND NOT "$ENV{TORCH_NNTILE_PREFIX}" STREQUAL "")
                set(TORCH_NNTILE_PREFIX "$ENV{TORCH_NNTILE_PREFIX}")
                set(_how "AUTO: the environment's")
            elseif(TORCH_NNTILE_PREFIX_PROBED AND torch_nntile_DIR)
                # As NNTILE_PREFIX: only what this configure looked for found.
                get_filename_component(TORCH_NNTILE_PREFIX "${torch_nntile_DIR}/../../.." ABSOLUTE)
            else()
                set(TORCH_NNTILE_PREFIX "")
                set(_how "AUTO: none: ${TORCH_NNTILE_PREFIX_NONE}")
            endif()
        ]==]
        CHECK [==[
            # Only where one was looked for under it (as NNTILE_PREFIX's),
            # with the same two answers, and a prefix given empty is none
            # here too.
            if(NOT "${TORCH_NNTILE_PREFIX}" STREQUAL ""
                    AND TORCH_NNTILE_PREFIX_PROBED AND NOT torch_nntile_FOUND)
                if(torch_nntile_DIR AND torch_nntile_NOT_FOUND_MESSAGE)
                    set(_unfit "its package configuration stopped: ${torch_nntile_NOT_FOUND_MESSAGE}")
                else()
                    set(_unfit "no torch_nntile package config (torch_nntileConfig.cmake) is under it")
                endif()
            endif()
        ]==]
        HINT "Pass the prefix libtorch_nntile was installed to, or -DTORCH_NNTILE_PREFIX=AUTO.")
    nntile_option_asked(TORCH_NNTILE_PREFIX TORCH_NNTILE_PREFIX_ASKED
        TORCH_NNTILE_PREFIX_ASKED_VALUE)
    if(TORCH_NNTILE_PREFIX_ASKED)
        _nntile_prefix_on_path("${TORCH_NNTILE_PREFIX_ASKED_VALUE}")
    endif()
    nntile_option(BUILD_LIBTORCH_NNTILE
        "Build LibTorch bridge libtorch_nntile (requires LibTorch)"
        AUTO_IF "NOT TORCH_NNTILE_PREFIX_ASKED"
            "a prefix is asked for (TORCH_NNTILE_PREFIX), so no libtorch_nntile is built here; the wheel links the installed one where it links a bridge"
        HINT "LibTorch: pip install torch, then pass its CMake prefix, -DCMAKE_PREFIX_PATH=\$(python -c 'import torch' -c 'print(torch.utils.cmake_prefix_path)')."
        REQUIRES "BUILD_LIBNNTILE OR nntile_FOUND"
            "a libnntile: built in this tree (BUILD_LIBNNTILE) or installed (NNTILE_PREFIX or CMAKE_PREFIX_PATH)"
        REQUIRES Torch_FOUND "LibTorch")
    nntile_option(BUILD_TORCH_NNTILE
        "Build torch_nntile Python product (_C extension + pip wheel)"
        HINT "libtorch_nntile is built here while BUILD_LIBTORCH_NNTILE is AUTO or ON (it needs LibTorch), or is taken from an install prefix on TORCH_NNTILE_PREFIX, NNTILE_PREFIX or CMAKE_PREFIX_PATH."
        REQUIRES "BUILD_LIBTORCH_NNTILE OR torch_nntile_FOUND"
            "a libtorch_nntile: built in this tree (BUILD_LIBTORCH_NNTILE) or installed (TORCH_NNTILE_PREFIX, NNTILE_PREFIX or CMAKE_PREFIX_PATH)"
        REQUIRES Torch_FOUND "LibTorch: the extension compiles against it"
        REQUIRES Python3_Interpreter_FOUND "a Python 3 interpreter")
    nntile_option(TORCH_NNTILE_WHEEL_REPAIR
        "Bundle the shared libraries into the torch_nntile wheel with auditwheel (manylinux CI); OFF keeps it loadable from the build tree"
        AUTO_IF 0 "asked for with -DTORCH_NNTILE_WHEEL_REPAIR=ON, never by default"
        REQUIRES BUILD_TORCH_NNTILE
            "the torch_nntile wheel (BUILD_TORCH_NNTILE): only a wheel is repaired")
    nntile_option_given(BUILD_LIBTORCH_NNTILE _given_bridge)
    nntile_option_given(BUILD_TORCH_NNTILE _given_wheel)
    if(NOT _given_bridge STREQUAL "OFF" OR NOT _given_wheel STREQUAL "OFF")
        nntile_probe_torch()
    endif()
    # The installed bridge is looked for under a prefix asked for, and
    # where the bridge is not built here, as the library above. It needs
    # LibTorch itself (its package config demands it), so it is looked for
    # only where LibTorch was found; and the wheel alone links it, so only
    # where the wheel may be built. (Its package config imports the library
    # it was built against, so it is not looked for for nothing.)
    set(TORCH_NNTILE_PREFIX_PROBED FALSE)
    set(TORCH_NNTILE_PREFIX_NONE "libtorch_nntile is built in this tree")
    if(_given_wheel STREQUAL "OFF")
        set(TORCH_NNTILE_PREFIX_NONE "the wheel is OFF (BUILD_TORCH_NNTILE), so none is linked")
    elseif(NOT Torch_FOUND)
        set(TORCH_NNTILE_PREFIX_NONE "LibTorch was not found, so none was looked for")
    elseif(NOT _given_bridge STREQUAL "ON"
            AND (TORCH_NNTILE_PREFIX_ASKED OR _given_bridge STREQUAL "OFF"))
        nntile_probe_installed_torch_nntile()
        set(TORCH_NNTILE_PREFIX_PROBED TRUE)
        set(TORCH_NNTILE_PREFIX_NONE "no installed libtorch_nntile was found")
    endif()
    # Resolved first, as NNTILE_PREFIX is.
    nntile_resolve_options(TORCH_NNTILE_PREFIX)
    if(NOT _given_wheel STREQUAL "OFF")
        nntile_probe_python()
    endif()
    nntile_resolve_options()
    # The wheel links an installed bridge only over an installed library:
    # the installed bridge was built against the one beside it, and its
    # package config imports that library's targets, which this tree would
    # build itself. The stop names the prefix the bridge is installed
    # under, and its first remedy passes that as the library's: it is the
    # bridge's prefix where one is asked for or was found, and else (one
    # given empty: the search went everywhere) the install prefix of the
    # package that was found. Each remedy names who gives the value it
    # would change (nntile_give).
    if(BUILD_TORCH_NNTILE AND NOT BUILD_LIBTORCH_NNTILE AND BUILD_LIBNNTILE)
        set(_bridge_prefix "${TORCH_NNTILE_PREFIX}")
        if("${_bridge_prefix}" STREQUAL "" AND torch_nntile_DIR)
            get_filename_component(_bridge_prefix "${torch_nntile_DIR}/../../.." ABSOLUTE)
        endif()
        nntile_give(NNTILE_PREFIX "${_bridge_prefix}" _give_prefix FIRST)
        nntile_give(BUILD_LIBNNTILE AUTO _give_library_auto)
        nntile_give(BUILD_LIBTORCH_NNTILE ON _give_bridge)
        nntile_give(BUILD_TORCH_NNTILE OFF _give_no_wheel)
        message(FATAL_ERROR "NNTile options: BUILD_TORCH_NNTILE would link "
            "an installed libtorch_nntile, installed under ${_bridge_prefix}, "
            "over a libnntile built in this tree: the installed bridge was "
            "built against the installed libnntile, and its package config "
            "imports that library's targets, which this tree builds itself. "
            "${_give_prefix} to link the library from "
            "there too (BUILD_LIBNNTILE follows it to OFF at AUTO, or "
            "${_give_library_auto}), or ${_give_bridge} to "
            "build the bridge here, or ${_give_no_wheel} to build no "
            "wheel.")
    endif()

    # The device kind is asked for, and nothing would carry it. The library
    # is OFF here given so, or at AUTO because a prefix is asked for: ON
    # builds it in either case, AUTO does not in the second. Each remedy
    # names who gives the value it would change (nntile_give): one the
    # enclosing project gave, no -D on the command line changes.
    if(_given_cuda STREQUAL "ON" AND NOT BUILD_LIBNNTILE
            AND NOT BUILD_TESTING AND NOT BUILD_LIBTORCH_NNTILE
            AND NOT BUILD_TORCH_NNTILE)
        nntile_give(BUILD_LIBNNTILE ON _give_library FIRST)
        nntile_give(NNTILE_ENABLE_CUDA OFF _drop_kind)
        message(FATAL_ERROR
            "NNTile option NNTILE_ENABLE_CUDA is ON and nothing would be "
            "built with the device kind: libnntile is not built, and "
            "neither is a test tree, the bridge or the wheel. "
            "${_give_library}, or ${_drop_kind}.")
    endif()
    if(NOT BUILD_LIBNNTILE AND NOT BUILD_LIBTORCH_NNTILE
            AND NOT BUILD_TORCH_NNTILE AND NOT BUILD_TESTING)
        nntile_give(BUILD_LIBNNTILE ON _give_library)
        message(FATAL_ERROR "NNTile options: nothing would be built. The "
            "\"NNTile option\" lines above say why each one is OFF; "
            "${_give_library} to build the library.")
    endif()
endmacro()

# nntile_configure_wheel_options()
#   The options of the torch_nntile wheel, where it is built
#   (BUILD_TORCH_NNTILE): its version and where it is written.
macro(nntile_configure_wheel_options)
    nntile_option(TORCH_NNTILE_WHEEL_VERSION
        "The version of the torch_nntile wheel"
        PARAMETER
        AUTO "2.0.0 with the CUDA device kind, 2.0.0+sim without it"
        RESOLVE [==[
            if(NNTILE_ENABLE_CUDA)
                set(TORCH_NNTILE_WHEEL_VERSION "2.0.0")
            else()
                set(TORCH_NNTILE_WHEEL_VERSION "2.0.0+sim")
            endif()
        ]==]
        CHECK [==[
            if(TORCH_NNTILE_WHEEL_VERSION STREQUAL "")
                set(_unfit "it is no version")
            elseif(NNTILE_ENABLE_CUDA AND TORCH_NNTILE_WHEEL_VERSION MATCHES "\\+sim")
                # The remedies name who gives the version (nntile_give).
                string(REPLACE "+sim" "" _plain "${TORCH_NNTILE_WHEEL_VERSION}")
                if("${_plain}" STREQUAL "")
                    nntile_give(TORCH_NNTILE_WHEEL_VERSION AUTO _remedy FIRST)
                    string(APPEND _remedy " to take the tree's default.")
                else()
                    nntile_give(TORCH_NNTILE_WHEEL_VERSION "${_plain}"
                        _give_plain FIRST)
                    nntile_give(TORCH_NNTILE_WHEEL_VERSION AUTO _give_auto)
                    set(_remedy "${_give_plain}, or ${_give_auto} to take ")
                    string(APPEND _remedy "the tree's default.")
                endif()
                message(WARNING
                    "torch_nntile wheel version ${TORCH_NNTILE_WHEEL_VERSION} is "
                    "the simulation wheel's, and this build has the CUDA device "
                    "kind: the wheel will not be built under it. ${_remedy}")
            elseif(NOT NNTILE_ENABLE_CUDA AND NOT TORCH_NNTILE_WHEEL_VERSION MATCHES "\\+sim")
                string(APPEND _sim "${TORCH_NNTILE_WHEEL_VERSION}" "+sim")
                nntile_give(TORCH_NNTILE_WHEEL_VERSION "${_sim}"
                    _give_sim FIRST)
                nntile_give(TORCH_NNTILE_WHEEL_VERSION AUTO _give_auto)
                message(WARNING
                    "torch_nntile wheel version ${TORCH_NNTILE_WHEEL_VERSION} is "
                    "the CUDA wheel's, and this build has no CUDA device kind: "
                    "the wheel will not be built under it. ${_give_sim}, "
                    "or ${_give_auto} to take the tree's "
                    "default, 2.0.0+sim.")
            endif()
        ]==])
    nntile_option(TORCH_NNTILE_WHEELHOUSE
        "The directory the torch_nntile wheel is written to"
        PARAMETER
        AUTO "the build directory's wheelhouse/"
        RESOLVE [==[
            set(TORCH_NNTILE_WHEELHOUSE "${CMAKE_BINARY_DIR}/wheelhouse")
        ]==]
        CHECK [==[
            if(TORCH_NNTILE_WHEELHOUSE STREQUAL "")
                set(_unfit "it is no directory")
            endif()
        ]==])
    nntile_resolve_options()
endmacro()

# nntile_configure_nnhaul_options()
#   The options of the nnhaul directory. Configured on its own (nnhaul/ as
#   the source directory), each is an option of that configure, and the
#   CUDA one probes for a compiler. A subproject of any other project adds
#   the library alone at AUTO: no suite, no install rule, no example
#   planner, and the CUDA kind only where the parent has enabled the CUDA
#   language; ON asks for the probe there where it has not, as it does on
#   its own. Embedded in NNTile, the enclosing tree gives the
#   switches all with nntile_set_option before it adds the directory: each
#   is then given (a user's cache entry of the same name is not read, and a
#   warning says so), and no probe runs: where the CUDA language is
#   enabled already, that configure's compiler is the fact. Of the two
#   parameters, the default chunk class is the user's everywhere; the
#   library's type the tree gives, SHARED, and a STATIC given there is
#   refused before the directory is added (cmake/NNTileBackends.cmake).
macro(nntile_configure_nnhaul_options)
    nntile_option(NNHAUL_ENABLE_CUDA
        "Build the CUDA device kind (needs a CUDA toolkit)"
        HINT "Put a CUDA toolkit on the PATH, or pass -DCMAKE_CUDA_COMPILER=<path to nvcc>. -DNNHAUL_ENABLE_CUDA=OFF builds without it."
        REQUIRES NNTILE_CUDA_COMPILER
            "a CUDA compiler (nvcc): looked for where the directory is configured on its own, or where the option is ON. As a subproject at AUTO, the enclosing project enables the CUDA language")
    nntile_option(NNHAUL_BUILD_TESTS "Build the nnhaul test suites"
        AUTO_IF NNHAUL_IS_TOP_LEVEL
            "a subproject builds them only when asked for (-DNNHAUL_BUILD_TESTS=ON)")
    nntile_option(NNHAUL_INSTALL "Install and export the nnhaul package"
        AUTO_IF NNHAUL_IS_TOP_LEVEL
            "a subproject installs it only when asked for (-DNNHAUL_INSTALL=ON)")
    nntile_option(NNHAUL_BUILD_EXAMPLES
        "Build the public-API example planner"
        AUTO_IF NNHAUL_IS_TOP_LEVEL
            "a subproject builds it only when asked for (-DNNHAUL_BUILD_EXAMPLES=ON)"
        REQUIRES NNHAUL_BUILD_TESTS
            "the nnhaul test suites (NNHAUL_BUILD_TESTS): the example planner is their plugin")
    nntile_option(NNHAUL_LIBRARY_TYPE
        "The nnhaul library: STATIC or SHARED"
        PARAMETER ONE_OF STATIC SHARED
        AUTO "a static library; the NNTile tree, which embeds the engine, gives SHARED"
        RESOLVE [==[set(NNHAUL_LIBRARY_TYPE STATIC)]==]
        HINT "Pass -DNNHAUL_LIBRARY_TYPE=STATIC or SHARED, or leave it at AUTO.")
    nntile_option(NNHAUL_DEFAULT_CHUNK_SIZE_MB
        "Default chunk class size in MiB (a positive power of two), used where the NNHAUL_CHUNK_SIZE_MB environment variable is unset"
        PARAMETER
        AUTO "the engine's own default"
        RESOLVE [==[set(NNHAUL_DEFAULT_CHUNK_SIZE_MB 4)]==]
        CHECK [==[
            if(NOT NNHAUL_DEFAULT_CHUNK_SIZE_MB MATCHES "^[1-9][0-9]*$")
                set(_unfit "it must be a positive integer number of MiB")
            else()
                # The powers of two are spelled out, not computed from the
                # value: a value too large for CMake's arithmetic would be
                # an error of the tool, not the option's refusal. 2^30 MiB
                # is a PiB, and no chunk class goes near it.
                set(_chunk_pow2 FALSE)
                set(_chunk_power 1)
                foreach(_chunk_k RANGE 0 30)
                    if(NNHAUL_DEFAULT_CHUNK_SIZE_MB STREQUAL "${_chunk_power}")
                        set(_chunk_pow2 TRUE)
                    endif()
                    math(EXPR _chunk_power "${_chunk_power} * 2")
                endforeach()
                if(NOT _chunk_pow2)
                    set(_unfit "it must be a power of two, 1 to 2^30: the chunk-addressing path is shift/mask")
                endif()
            endif()
        ]==]
        HINT "Pass a power of two in MiB, or -DNNHAUL_DEFAULT_CHUNK_SIZE_MB=AUTO.")
    nntile_option_given(NNHAUL_ENABLE_CUDA _given_cuda)
    if(NOT _given_cuda STREQUAL "OFF")
        if(CMAKE_CUDA_COMPILER_LOADED)
            # The enclosing configure enabled the language: its compiler
            # is the fact. Nothing is looked for.
            set(NNTILE_CUDA_COMPILER "${CMAKE_CUDA_COMPILER}")
        elseif(NNHAUL_IS_TOP_LEVEL OR _given_cuda STREQUAL "ON")
            # On its own, or asked for: the compiler is looked for.
            nntile_probe_cuda_compiler()
        endif()
        # At AUTO as a subproject of a project without the CUDA language,
        # nothing is looked for: the kind is not built.
    endif()
    nntile_resolve_options()
endmacro()
