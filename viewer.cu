#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <windowsx.h>
#include <GL/gl.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "viewer.h"

namespace {
constexpr wchar_t WINDOW_CLASS[] = L"KMeansCudaViewer";

struct Vertex {
    float3 position;
    uchar4 color;
};
static_assert(sizeof(Vertex) == 16);

struct Viewer {
    HWND window = nullptr;
    HDC dc = nullptr;
    HGLRC context = nullptr;
    std::vector<Vertex> vertices;
    Vertex* device_vertices = nullptr;
    double* points = nullptr;
    int* clusters = nullptr;
    bool registered = false;
    bool running = true;
    bool failed = false;
    int mouse_x = 0, mouse_y = 0;
    int point_count = 0;
    int cluster_count = 0;
    double3 center{};
    double extent = 1;
    float yaw = 0.6f, pitch = -0.3f;
} viewer;

void require(bool success, const char* message) {
    if (!success) throw std::runtime_error(message);
}

void cudaCheck(cudaError_t error, const char* operation) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
#define CUDA(call) cudaCheck((call), #call)

__constant__ unsigned int colors[20] = {
    0xe6194b, 0x3cb44b, 0xffe119, 0x4363d8, 0xf58231,
    0x911eb4, 0x46f0f0, 0xf032e6, 0xbcf60c, 0xfabebe,
    0x008080, 0xe6beff, 0x9a6324, 0xfffac8, 0x800000,
    0xaaffc3, 0x808000, 0xffd8b1, 0xaaaaff, 0xffffff
};

__global__ void prepareVertices(Vertex* output, const double* points,const int* clusters, int N, int k,double3 center, double extent, float4 rotation) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N + 6) return;
    float3 position;
    unsigned int color;
    if (i < N) {
        position = make_float3(static_cast<float>((points[i] - center.x) / extent * 0.85),static_cast<float>((points[N + i] - center.y) / extent * 0.85),static_cast<float>((points[2 * N + i] - center.z) / extent * 0.85));
        const int cluster = clusters[i];
        color = cluster >= 0 && cluster < k ? colors[cluster] : 0xffffff;
    } else {
        const int axis = (i - N) / 2;
        const float end = (i - N) % 2 == 0 ? -1.15f : 1.15f;
        position = make_float3(axis == 0 ? end : 0.0f,axis == 1 ? end : 0.0f,axis == 2 ? end : 0.0f);
        color = axis == 0 ? 0xff6666 : (axis == 1 ? 0x66ff66 : 0x6699ff);
    }
    const float x = rotation.x * position.x + rotation.y * position.z;
    const float z = -rotation.y * position.x + rotation.x * position.z;
    output[i].position = make_float3(x, rotation.z * position.y - rotation.w * z,rotation.w * position.y + rotation.z * z);
    output[i].color = make_uchar4((color >> 16) & 255, (color >> 8) & 255, color & 255, 255);
}

void preparePoints(int N, int k, const double* points, const int* clusters) {
    viewer.point_count = N;
    viewer.cluster_count = k;
    double minimum[3] = {points[0], points[N], points[2 * N]};
    double maximum[3] = {points[0], points[N], points[2 * N]};
    for (int axis = 0; axis < 3; ++axis) {
        for (int i = 0; i < N; ++i) {
            const double value = points[axis * N + i];
            require(std::isfinite(value), "Point coordinates must be finite.");
            minimum[axis] = std::min(minimum[axis], value);
            maximum[axis] = std::max(maximum[axis], value);
        }
    }
    viewer.center = make_double3(minimum[0] / 2 + maximum[0] / 2,minimum[1] / 2 + maximum[1] / 2,minimum[2] / 2 + maximum[2] / 2);
    viewer.extent = 0;
    for (int axis = 0; axis < 3; ++axis)
        viewer.extent = std::max(viewer.extent, maximum[axis] / 2 - minimum[axis] / 2);
    if (viewer.extent == 0) viewer.extent = 1;

    const size_t bytes = static_cast<size_t>(N + 6) * sizeof(Vertex);
    viewer.vertices.resize(N + 6);
    CUDA(cudaMalloc(&viewer.points, static_cast<size_t>(N) * 3 * sizeof(double)));
    CUDA(cudaMemcpy(viewer.points, points, static_cast<size_t>(N) * 3 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA(cudaMalloc(&viewer.clusters, static_cast<size_t>(N) * sizeof(int)));
    CUDA(cudaMemcpy(viewer.clusters, clusters, static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA(cudaMalloc(&viewer.device_vertices, bytes));

    glEnable(GL_DEPTH_TEST);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);
    glVertexPointer(3, GL_FLOAT, sizeof(Vertex), &viewer.vertices[0].position.x);
    glColorPointer(4, GL_UNSIGNED_BYTE, sizeof(Vertex), &viewer.vertices[0].color.x);
}

bool drawFrame() {
    RECT area;
    if (!GetClientRect(viewer.window, &area)) return false;
    if (area.right == 0 || area.bottom == 0) return true;

    const float4 rotation = make_float4(std::cos(viewer.yaw), std::sin(viewer.yaw),std::cos(viewer.pitch), std::sin(viewer.pitch));
    prepareVertices<<<(viewer.point_count + 6 + 255) / 256, 256>>>(viewer.device_vertices, viewer.points, viewer.clusters,viewer.point_count, viewer.cluster_count, viewer.center, viewer.extent, rotation);
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpy(viewer.vertices.data(), viewer.device_vertices,viewer.vertices.size() * sizeof(Vertex), cudaMemcpyDeviceToHost));

    glViewport(0, 0, area.right, area.bottom);
    glClearColor(0.04f, 0.05f, 0.075f, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    const double aspect = static_cast<double>(area.right) / area.bottom;
    const double height = 0.06 / std::min(aspect, 1.0);
    glFrustum(-height * aspect, height * aspect, -height, height, 0.1, 100);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glTranslatef(0, 0, -4);
    glPointSize(2);
    glDrawArrays(GL_POINTS, 0, viewer.point_count);
    glLineWidth(1.5f);
    glDrawArrays(GL_LINES, viewer.point_count, 6);
    return glGetError() == GL_NO_ERROR && SwapBuffers(viewer.dc);
}

LRESULT CALLBACK windowProc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
    switch (message) {
    case WM_CLOSE:
        viewer.running = false;
        return 0;
    case WM_KEYDOWN:
        if (wparam == VK_ESCAPE) viewer.running = false;
        return 0;
    case WM_LBUTTONDOWN:
        viewer.mouse_x = GET_X_LPARAM(lparam);
        viewer.mouse_y = GET_Y_LPARAM(lparam);
        SetCapture(window);
        return 0;
    case WM_LBUTTONUP:
        ReleaseCapture();
        return 0;
    case WM_MOUSEMOVE:
        if (wparam & MK_LBUTTON) {
            viewer.yaw += (GET_X_LPARAM(lparam) - viewer.mouse_x) * 0.01f;
            viewer.pitch = std::clamp(viewer.pitch + (GET_Y_LPARAM(lparam) - viewer.mouse_y) * 0.01f, -1.55f, 1.55f);
            viewer.mouse_x = GET_X_LPARAM(lparam);
            viewer.mouse_y = GET_Y_LPARAM(lparam);
            InvalidateRect(window, nullptr, FALSE);
        }
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT paint;
        BeginPaint(window, &paint);
        try {
            require(drawFrame(), "OpenGL drawing failed.");
        } catch (const std::exception& error) {
            fprintf(stderr, "Viewer drawing error: %s\n", error.what());
            viewer.failed = true;
            viewer.running = false;
        }
        EndPaint(window, &paint);
        return 0;
    }
    case WM_ERASEBKGND:
        return 1;
    }
    return DefWindowProcW(window, message, wparam, lparam);
}

void createWindow() {
    const HINSTANCE instance = GetModuleHandleW(nullptr);
    WNDCLASSW type{};
    type.style = CS_OWNDC | CS_HREDRAW | CS_VREDRAW;
    type.lpfnWndProc = windowProc;
    type.hInstance = instance;
    type.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    type.lpszClassName = WINDOW_CLASS;
    require(RegisterClassW(&type) != 0, "Cannot register the viewer window.");
    viewer.registered = true;
    viewer.window = CreateWindowExW(0, WINDOW_CLASS, L"CUDA KMeans - 3D", WS_OVERLAPPEDWINDOW,CW_USEDEFAULT, CW_USEDEFAULT, 1000, 760,nullptr, nullptr, instance, nullptr);
    require(viewer.window != nullptr, "Cannot create the viewer window.");
    viewer.dc = GetDC(viewer.window);
    require(viewer.dc != nullptr, "Cannot get the window device context.");
    PIXELFORMATDESCRIPTOR pixel{};
    pixel.nSize = sizeof(pixel);
    pixel.nVersion = 1;
    pixel.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pixel.iPixelType = PFD_TYPE_RGBA;
    pixel.cColorBits = 24;
    pixel.cDepthBits = 24;
    const int format = ChoosePixelFormat(viewer.dc, &pixel);
    require(format && SetPixelFormat(viewer.dc, format, &pixel), "Cannot set the OpenGL pixel format.");
    viewer.context = wglCreateContext(viewer.dc);
    require(viewer.context && wglMakeCurrent(viewer.dc, viewer.context), "Cannot create the OpenGL context.");
}

bool closeViewer() {
    bool success = true;
    auto cudaRelease = [&](cudaError_t error) {
        if (error != cudaSuccess) {
            fprintf(stderr, "Viewer cleanup: %s\n", cudaGetErrorString(error));
            success = false;
        }
    };
    auto windowsRelease = [&](bool ok) {
        if (!ok) {
            fprintf(stderr, "Viewer cleanup: Windows error %lu\n", GetLastError());
            success = false;
        }
    };
    if (viewer.device_vertices) cudaRelease(cudaFree(viewer.device_vertices));
    if (viewer.clusters) cudaRelease(cudaFree(viewer.clusters));
    if (viewer.points) cudaRelease(cudaFree(viewer.points));
    if (viewer.context) {windowsRelease(wglMakeCurrent(nullptr, nullptr) != 0);windowsRelease(wglDeleteContext(viewer.context) != 0);
    }
    if (viewer.dc) windowsRelease(ReleaseDC(viewer.window, viewer.dc) != 0);
    if (viewer.window) windowsRelease(DestroyWindow(viewer.window) != 0);
    if (viewer.registered) windowsRelease(UnregisterClassW(WINDOW_CLASS, GetModuleHandleW(nullptr)) != 0);
    return success;
}
#undef CUDA
}

int showClusters3D(int N, int k, const double* points, const int* clusters) {
    if (N < 1 || k < 2 || k > 20 || !points || !clusters) return 1;
    viewer = Viewer{};
    int status = 0;
    try {
        createWindow();
        preparePoints(N, k, points, clusters);
        ShowWindow(viewer.window, SW_SHOW);
        printf("3D viewer: drag with the left mouse button to rotate; Esc closes.\n");
        fflush(stdout);
        MSG message;
        while (viewer.running) {
            const int result = GetMessageW(&message, nullptr, 0, 0);
            require(result != -1, "Cannot read window messages.");
            if (result == 0) break;
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        if (viewer.failed) status = 1;
    } catch (const std::exception& error) {
        fprintf(stderr, "Viewer error: %s\n", error.what());
        status = 1;
    }
    if (!closeViewer()) status = 1;
    return status;
}
