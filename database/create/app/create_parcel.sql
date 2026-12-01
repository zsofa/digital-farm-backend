CREATE TABLE app.parcel (
    id BIGSERIAL PRIMARY KEY,
    farm_id BIGINT NOT NULL
        REFERENCES app.farm (id)
        ON DELETE CASCADE,
    name VARCHAR(150) NOT NULL,
    geometry public.geometry(Polygon, 4326) NOT NULL,
    official_area_ha NUMERIC(10,3) NOT NULL
        CHECK (official_area_ha > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    deactivated_at TIMESTAMPTZ,
    revision INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX idx_parcel_geometry
    ON app.parcel USING GIST (geometry);