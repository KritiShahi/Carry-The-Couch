{{/* Name of each part: <release>-postgres, <release>-api, ... */}}
{{- define "sim.name" -}}{{ .Release.Name }}-{{ .part }}{{- end -}}

{{- define "sim.labels" -}}
app.kubernetes.io/name: {{ .part }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/part-of: sim-platform
{{- end -}}

{{- define "sim.selector" -}}
app.kubernetes.io/name: {{ .part }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
{{- end -}}

{{/* Database and Valkey addresses, for the API and the dispatcher. */}}
{{- define "sim.serviceEnv" -}}
- name: POSTGRES_PASSWORD
  valueFrom:
    secretKeyRef: {name: {{ .Release.Name }}-postgres, key: password}
- name: DATABASE_URL
  value: postgresql://sim:$(POSTGRES_PASSWORD)@{{ .Release.Name }}-postgres:5432/sim
- name: VALKEY_URL
  value: redis://{{ .Release.Name }}-valkey:6379/0
{{- end -}}

{{/* The model and replay folders, and a larger /dev/shm for Ray's object store. */}}
{{- define "sim.rayVolumes" -}}
- name: models
  hostPath: {path: {{ .Values.hostPaths.models }}, type: Directory}
- name: replays
  hostPath: {path: {{ .Values.hostPaths.replays }}, type: Directory}
- name: shm
  emptyDir: {medium: Memory, sizeLimit: 512Mi}
{{- end -}}

{{- define "sim.rayMounts" -}}
- {name: models, mountPath: /data/models, readOnly: true}
- {name: replays, mountPath: /data/replays}
- {name: shm, mountPath: /dev/shm}
{{- end -}}

{{- define "sim.rayEnv" -}}
- {name: SIM_MODEL_PATH, value: /data/models/{{ .Values.modelFile }}}
- {name: RAY_USAGE_STATS_ENABLED, value: "0"}
{{- end -}}
