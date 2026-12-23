cmake_minimum_required(VERSION 3.22.1)

project("native-lib")

add_library(
        native-lib
        SHARED
        alvps1.cpp)

target_link_libraries(
        native-lib
        android
        log)
