cmake_minimum_required(VERSION 3.16)
project(RADIANT LANGUAGES NONE)

include(CTest)
option(RADIANT_TEST_PYSCF "Run the molecular regression suites" ON)

if(BUILD_TESTING)
    find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
    set(serial_env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${serial_env}
        "${Python3_EXECUTABLE}" -c "import numpy, scipy"
        RESULT_VARIABLE dependency_status ERROR_VARIABLE dependency_error)
    if(NOT dependency_status EQUAL 0)
        message(FATAL_ERROR "Regression environment requires NumPy and SciPy: ${dependency_error}")
    endif()

    function(radiant_test suite label)
        add_test(NAME ${suite} COMMAND "${Python3_EXECUTABLE}" -m unittest -v ${ARGN})
        set_tests_properties(${suite} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/src;PYTHONDONTWRITEBYTECODE=1;${serial_env}"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests"
            LABELS "${label}" RUN_SERIAL TRUE TIMEOUT 180)
    endfunction()

    radiant_test(numerics core test_numerics)
    radiant_test(propagation core test_propagation)
    radiant_test(backend_validation core test_backend_validation)

    if(RADIANT_TEST_PYSCF)
        execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${serial_env}
            "${Python3_EXECUTABLE}" -c "import pyscf; assert tuple(map(int, pyscf.__version__.split('.')[:2])) >= (2, 12)"
            RESULT_VARIABLE dependency_status ERROR_VARIABLE dependency_error)
        if(NOT dependency_status EQUAL 0)
            message(FATAL_ERROR "Molecular regression environment requires PySCF >=2.12: ${dependency_error}")
        endif()
        radiant_test(pyscf molecular test_pyscf test_execution test_input)
        radiant_test(nac molecular test_nac)
        radiant_test(mash molecular test_mash)
        radiant_test(restart molecular test_restart)
        radiant_test(reproduction molecular test_reproduction)
    endif()
endif()
