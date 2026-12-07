class RobotState:

    def __init__(self, robot_id, radius, max_v, max_a):
        self.id = robot_id
        self.radius = radius
        self.max_v = max_v
        self.max_a = max_a
        
        self.current_t = 0.0
        self.current_curve_idx = 0
        self.status = "running"

        self.R = set()
        self.PH = set()

    def reset(self):
        self.current_t = 0.0
        self.current_curve_idx = 0
        self.status = "running"
        self.R = set()
        self.PH = set()

    def needs_resources(self):
        return [r for r in self.R if r not in self.PH]
    
    def update_control_points(self, sectors_on_curve, curve_length):
        braking_dist = (self.max_v**2) / (2 * self.max_a)
        delta_t_braking = braking_dist / curve_length
        for sector in sectors_on_curve:
            if sector.is_private:
                continue
            sector.t_critical = max(0.0, sector.t_l[0] - delta_t_braking)
            sector.t_query = max(0.0, sector.t_critical - 0.05)

    def is_inside_owned_sector(self, sectors_on_curve):
        for sector in sectors_on_curve:
            if sector.t_l[0] <= self.current_t <= sector.t_u[0]:
                if all(res in self.PH for res in sector.resource_ids):
                    return True
        return False

    def is_inside_any_sector(self, sectors_on_curve):
        # Collision sectors take priority over private at shared boundaries
        for sector in sectors_on_curve:
            if not sector.is_private and sector.t_l[0] <= self.current_t <= sector.t_u[0]:
                return True, sector
        for sector in sectors_on_curve:
            if sector.is_private and sector.t_l[0] <= self.current_t <= sector.t_u[0]:
                return True, sector
        return False, None

    def check_for_events(self, sectors_on_curve):
        events = []

        for sector in sectors_on_curve:
            if sector.is_private:
                continue

            if self.current_t >= sector.t_query and self.current_t < sector.t_l[0]:
                resources_needed = [r for r in sector.resource_ids if r not in self.PH]
                if resources_needed and not any(r in self.R for r in resources_needed):
                    events.append(("EVENT_GET_ACCESS", sector.resource_ids, sector.t_query))

            if self.current_t >= sector.t_critical and self.current_t < sector.t_l[0]:
                if not all(res in self.PH for res in sector.resource_ids):
                    events.append(("EVENT_BRAKE", sector.resource_ids, sector.t_critical))

        for event_type in ["EVENT_GET_ACCESS", "EVENT_BRAKE"]:
            for event in events:
                if event[0] == event_type:
                    return event[0], event[1]
            
        return None, None
    
    def get_sectors_until_next_private(self, all_path_sectors, num_total_curves):
        needed_sectors = []

        for curve_idx in range(self.current_curve_idx, num_total_curves):
            sorted_sectors = sorted(
                all_path_sectors.get(curve_idx, []),
                key=lambda s: s.t_l[0]
            )

            found_private = False
            for sector in sorted_sectors:
                if curve_idx == self.current_curve_idx and sector.t_u[0] <= self.current_t:
                    continue  # already behind us

                if sector.is_private:
                    found_private = True
                    break

                needed_sectors.append(sector)

            if not sorted_sectors:
                found_private = True  # curve with no sectors is treated as private

            if found_private:
                break

        return needed_sectors
    
    def get_upcoming_sectors(self, all_path_sectors, num_total_curves, lookahead_curves=2):
        upcoming = []
        for i in range(lookahead_curves):
            curve_idx = (self.current_curve_idx + i) % num_total_curves
            if curve_idx in all_path_sectors:
                for sector in all_path_sectors[curve_idx]:
                    if sector.is_private:
                        continue
                    if i == 0:
                        if sector.t_l[0] > self.current_t:
                            upcoming.append((curve_idx, sector))
                    else:
                        upcoming.append((curve_idx, sector))
        return upcoming

    def in_private_sector(self, current_curve_sector):
        # A collision sector at the boundary takes priority over a private one
        for sector in current_curve_sector:
            if not sector.is_private and sector.t_l[0] <= self.current_t <= sector.t_u[0]:
                return False
        for sector in current_curve_sector:
            if sector.is_private and sector.t_l[0] <= self.current_t <= sector.t_u[0]:
                return True
        return True
        