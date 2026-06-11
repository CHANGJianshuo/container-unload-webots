"""2D occupancy-grid Dijkstra planner (carried over from the Gazebo project,
cleaned up: planner is scene-agnostic, obstacles are injected by the caller)."""
import heapq

import numpy as np


class GridPlanner:
    def __init__(self, x_range, y_range, res=0.2):
        self.res = res
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.nx = int((self.x_max - self.x_min) / res) + 1
        self.ny = int((self.y_max - self.y_min) / res) + 1
        self.grid = np.zeros((self.nx, self.ny), dtype=bool)

    def _to_cell(self, x, y):
        ci = int(round((x - self.x_min) / self.res))
        cj = int(round((y - self.y_min) / self.res))
        return (max(0, min(ci, self.nx - 1)), max(0, min(cj, self.ny - 1)))

    def _to_world(self, ci, cj):
        return (self.x_min + ci * self.res, self.y_min + cj * self.res)

    def mark_box(self, cx, cy, half_x, half_y, inflate=0.0):
        hx, hy = half_x + inflate, half_y + inflate
        i0, j0 = self._to_cell(cx - hx, cy - hy)
        i1, j1 = self._to_cell(cx + hx, cy + hy)
        self.grid[i0:i1 + 1, j0:j1 + 1] = True

    def plan(self, start_xy, goal_xy):
        """Dijkstra. Returns simplified waypoint list (turning points only)."""
        si, sj = self._to_cell(*start_xy)
        gi, gj = self._to_cell(*goal_xy)

        # if goal cell blocked, snap to nearest free cell
        if self.grid[gi, gj]:
            best, bd = None, 1e9
            for di in range(-3, 4):
                for dj in range(-3, 4):
                    ni, nj = gi + di, gj + dj
                    if 0 <= ni < self.nx and 0 <= nj < self.ny and not self.grid[ni, nj]:
                        d = di * di + dj * dj
                        if d < bd:
                            bd, best = d, (ni, nj)
            if best is None:
                return None
            gi, gj = best

        dist = np.full((self.nx, self.ny), np.inf)
        dist[si, sj] = 0.0
        prev = {}
        heap = [(0.0, si, sj)]
        dirs = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
                (-1, -1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (1, 1, 1.414)]

        while heap:
            d, ci, cj = heapq.heappop(heap)
            if (ci, cj) == (gi, gj):
                break
            if d > dist[ci, cj]:
                continue
            for di, dj, cost in dirs:
                ni, nj = ci + di, cj + dj
                if 0 <= ni < self.nx and 0 <= nj < self.ny and not self.grid[ni, nj]:
                    nd = d + cost
                    if nd < dist[ni, nj]:
                        dist[ni, nj] = nd
                        prev[(ni, nj)] = (ci, cj)
                        heapq.heappush(heap, (nd, ni, nj))

        if (gi, gj) not in prev and (si, sj) != (gi, gj):
            return None

        path = []
        c = (gi, gj)
        while c in prev:
            path.append(self._to_world(*c))
            c = prev[c]
        path.reverse()
        if not path:
            return [goal_xy]

        # keep only turning points
        simple = [path[0]]
        for i in range(1, len(path) - 1):
            d1 = (path[i][0] - path[i-1][0], path[i][1] - path[i-1][1])
            d2 = (path[i+1][0] - path[i][0], path[i+1][1] - path[i][1])
            if abs(d1[0] - d2[0]) > 1e-6 or abs(d1[1] - d2[1]) > 1e-6:
                simple.append(path[i])
        simple.append(path[-1])
        return simple
